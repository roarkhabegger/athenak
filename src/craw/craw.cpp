//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file craw.cpp
//! \brief implementation of CosmicRayAW class constructor and destructor

#include <cfloat>   // FLT_MIN
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "bvals/bvals.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "units/units.hpp"
#include "craw/craw.hpp"

namespace craw {
//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters

CosmicRayAW::CosmicRayAW(MeshBlockPack *ppack, ParameterInput *pin) :
    u0("craw_u0",1,1,1,1,1),
    u1("craw_u1",1,1,1,1,1),
    coarse_u0("craw_coarse_u0",1,1,1,1,1),
    uflx("craw_uflx",1,1,1,1,1),
    uflx_aniso("craw_uflx_aniso",1,1,1,1,1),
    uface_cr("craw_uface_cr",1,1,1,1),
    crflx_adv("craw_crflx_adv",1,1,1,1,1),
    dtnew(0.0),
    subcycle_seconds(0.0),
    nsubcycles(0),
    pmy_pack(ppack) {
  
  // Code-unit scales come from the units module when <units> is present. Without it, the
  // code units are used as-is and chi, alpha, v_A are read as input scalars.
  units::Units *pu = pmy_pack->punit;
  has_units = (pu != nullptr);
  const Real proton_mass_g = 1.67262192e-24;   // g
  const Real c_cgs = 2.99792458e10;            // cm/s
  // v_max is the reduced speed of light, read as a multiple of the actual speed of light:
  // v_max [code velocity] = value * c / v_unit, with c / v_unit = pu->speed_of_light().
  // Without <units> the speed of light is not known in code units, so the value is taken as a
  // code velocity.
  if (has_units) {
    v_max = pin->GetReal("craw","v_max")*pu->speed_of_light();
  } else {
    v_max = pin->GetOrAddReal("craw","v_max",100.0);
  }
  // lorentz and m_cr set the CR bin and do not change with the fluid
  lorentz = pin->GetOrAddReal("craw","lorentz",2.0);
  N_cr = pin->GetOrAddInteger("craw","ncr_sub",2);  // CR substeps per fluid step (even)
  // Strang split: N_cr/2 subcycles before and N_cr/2 after the fluid update, so N_cr must
  // be a positive even integer. 
  if (N_cr < 1 || N_cr % 2 != 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<craw>/ncr_sub = " << N_cr << " must be a positive even integer"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  rtol = pin->GetOrAddReal("craw","rtol",1.0e-2);
  // constant-kappa mode (code units): when > 0 the wave energies are set from 1/(3 kappa chi)
  // each source step instead of being integrated (paper: 1/(3 kappa_pm) = chi E_pm)
  // kappa is given in cgs (cm^2/s); converted to code units once here, so each solver can use
  // E_+- = 1/(3 kappa_code chi) with the chi it already computes.
  Real kappa_fallback_cgs = pin->GetOrAddReal("craw","kappa",0.0);
  // one kappa per run: both families take the same code value, and the family that is
  // prescribed is chosen per cell from the CR flux sign in CRAWSrcTerms
  Real kappa_plus_cgs = kappa_fallback_cgs;
  Real kappa_minus_cgs = kappa_fallback_cgs;
  if (has_units) {
    Real kappa_unit = pu->time_cgs()/(pu->length_cgs()*pu->length_cgs());
    kappa_plus_code = kappa_plus_cgs*kappa_unit;
    kappa_minus_code = kappa_minus_cgs*kappa_unit;
  } else {
    kappa_plus_code = kappa_plus_cgs;
    kappa_minus_code = kappa_minus_cgs;
  }
  // source integrator: semi (the semi-implicit predictor/corrector) or exp (exponential)
  std::string src_int = pin->GetOrAddString("craw","src_int","semi");
  if (src_int == "exp") {
    src_exp = true;
  } else if (src_int == "semi") {
    src_exp = false;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<craw> src_int must be semi or exp" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // CR pressures and floors live in the CR equation of state (creos.hpp)
  pcreos = new CREOS(pin);

  m_cr = pin->GetOrAddReal("craw","m_cr",1.0) * proton_mass_g;


  // CR coupling needs the magnetic field (Alfven speed, chi), so <craw> requires <mhd>.
  // Hydro-only and standalone CR runs are rejected.
  if (pmy_pack->pmhd == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<craw> requires <mhd>; hydro-only and standalone CR runs are not supported"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // B-independent prefactors (cgs) for chi and alpha, used with <units>. The source step
  // evaluates chi and alpha per cell from the local MHD state.
  if (has_units && !pmy_pack->pmhd->peos->eos_data.is_ideal) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "<craw> with <mhd> requires an ideal-gas EOS (alpha uses P/rho)" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (has_units) {
    // chi = chi_coef / B_gauss, in code units. Paper Sec. 3.1: 1/(3 kappa) = (3 pi/8) e B/(gamma m c^3) E/B^2,
    // so chi = (3 pi/8) e/(gamma m c^3 B). 
    // with the actual speed of light (c^3 is not a reduced-c factor). The integrator advances in
    // code time, so a physical rate R [1/s] is R*t_unit per code time. Hence the code-unit chi is
    // chi_cgs * v_unit^2 * p_unit * t_unit, and chi * v_A^2 * T is a rate per code time.
    chi_coef = (3.0*M_PI/8.0)*4.803e-10/(lorentz*m_cr*c_cgs*c_cgs*c_cgs)
               * SQR(pu->velocity_cgs())*pu->pressure_cgs()*pu->time_cgs();
    // alpha = alpha_coef / B_gauss * sqrt(P/rho)_code * alpha_unit, from the paper's
    // Q = alpha eps^2 with alpha = (sqrt(pi)/4) e / (gamma m c^2 B) sqrt(P/rho). Same CR mass m
    // as chi.
    alpha_coef = (std::sqrt(M_PI)/4.0)*4.803e-10/(lorentz*m_cr*c_cgs*c_cgs)
                 * pu->velocity_cgs()*pu->pressure_cgs()*pu->time_cgs();
  }

  if (!has_units) {
    // code units: chi and alpha are input scalars, not scaled with B, P, rho
    chi = pin->GetReal("craw","chi");
    alpha = pin->GetReal("craw","alpha");
  } else {
    // with <units>, chi and alpha are set per cell in the source step from the MHD state
    chi = 0.0;
    alpha = 0.0;
  }


  // allocate arrays for nvars variables over all meshblocks in this pack
  int nmb = pmy_pack->nmb_thispack;
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
  Kokkos::realloc(u0, nmb, nvars, ncells3, ncells2, ncells1);
  Kokkos::realloc(u1, nmb, nvars, ncells3, ncells2, ncells1);
  Kokkos::realloc(uflx.x1f, nmb, nvars, ncells3, ncells2, ncells1+1);
  Kokkos::realloc(uflx.x2f, nmb, nvars, ncells3, ncells2+1, ncells1);
  Kokkos::realloc(uflx.x3f, nmb, nvars, ncells3+1, ncells2, ncells1);
  Kokkos::realloc(uflx_aniso.x1f, nmb, nvars, ncells3, ncells2, ncells1+1);
  Kokkos::realloc(uflx_aniso.x2f, nmb, nvars, ncells3, ncells2+1, ncells1);
  Kokkos::realloc(uflx_aniso.x3f, nmb, nvars, ncells3+1, ncells2, ncells1);
  Kokkos::realloc(ec_sub, nmb, ncells3, ncells2, ncells1);

  // adiabatic CR step: reconstructed L/R cell states and face outputs, all directions
  Kokkos::realloc(wl_cr, nmb, nvars, ncells3, ncells2, ncells1);
  Kokkos::realloc(wr_cr, nmb, nvars, ncells3, ncells2, ncells1);
  Kokkos::realloc(uface_cr.x1f, nmb, ncells3, ncells2, ncells1+1);
  Kokkos::realloc(uface_cr.x2f, nmb, ncells3, ncells2+1, ncells1);
  Kokkos::realloc(uface_cr.x3f, nmb, ncells3+1, ncells2, ncells1);
  Kokkos::realloc(crflx_adv.x1f, nmb, nvars, ncells3, ncells2, ncells1+1);
  Kokkos::realloc(crflx_adv.x2f, nmb, nvars, ncells3, ncells2+1, ncells1);
  Kokkos::realloc(crflx_adv.x3f, nmb, nvars, ncells3+1, ncells2, ncells1);
  if (pmy_pack->pmesh->multilevel) {
    int n_ccells1 = indcs.cnx1 + 2*(indcs.ng);
    int n_ccells2 = (indcs.cnx2 > 1)? (indcs.cnx2 + 2*(indcs.ng)) : 1;
    int n_ccells3 = (indcs.cnx3 > 1)? (indcs.cnx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(coarse_u0, nmb, nvars, n_ccells3, n_ccells2, n_ccells1);
  }

  // allocate boundary buffers for cell-centered variables
  pbval_u = new MeshBoundaryValuesCC(ppack, pin, false);
  pbval_u->InitializeBuffers(nvars);
}

//----------------------------------------------------------------------------------------
// destructor

//----------------------------------------------------------------------------------------
//! \fn int CosmicRayAW::NSubcycles
//! \brief Number of CR subcycles per fluid step: even, at least 2. The step is
//! dt = min(N_cr dt_cr,req, dt_mhd), so when the fluid limit sets the step, subcycles finer than
//! the CR CFL are wasted. The count is therefore capped at floor(dt_step / dt_cr,req), with
//! dt_cr,req = cfl * dx_min / (v_max sqrt(gamma_cr - 1)), so each subcycle stays at least
//! dt_cr,req. The step itself is unchanged.

int CosmicRayAW::NSubcycles(Real dt_step) {
  auto &ms = pmy_pack->pmb->mb_size.h_view(0);
  Real dxmin = ms.dx1;
  if (pmy_pack->pmesh->multi_d) dxmin = std::min(dxmin, ms.dx2);
  if (pmy_pack->pmesh->three_d) dxmin = std::min(dxmin, ms.dx3);
  Real dt_cr_req = pmy_pack->pmesh->cfl_no*dxmin/(v_max*std::sqrt(gamma_cr - 1.0));
  int nmax = static_cast<int>(std::floor(dt_step/dt_cr_req));
  int n = std::min(N_cr, nmax);
  return std::max(2, 2*(n/2));
}

CosmicRayAW::~CosmicRayAW() {
  delete pbval_u;
  delete pcreos;
}

} // namespace craw
