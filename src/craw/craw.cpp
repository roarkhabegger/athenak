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
  // v_max default 100 code velocities; capped at c only when c is known in code units
  v_max = pin->GetOrAddReal("craw","v_max",100.0);
  if (has_units) v_max = std::min(pu->speed_of_light(), v_max);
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
  atol = pin->GetOrAddReal("craw","atol",1.0e-8);
  rtol = pin->GetOrAddReal("craw","rtol",1.0e-6);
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
    // chi with B_gauss left out, in code units. The gyroresonant force has c^3 with the actual
    // speed of light.
    chi_coef = (3.0*M_PI/8.0)*4.803e-10/(lorentz*m_cr*c_cgs*c_cgs*c_cgs)
               * SQR(pu->velocity_cgs())*pu->time_cgs()*pu->density_cgs()
               * SQR(pu->velocity_cgs());
    // alpha with B_gauss and sqrt(kT/m_p) left out
    alpha_coef = (std::sqrt(M_PI)/4.0)*4.803e-10/(lorentz*proton_mass_g*c_cgs*c_cgs);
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

CosmicRayAW::~CosmicRayAW() {
  delete pbval_u;
  delete pcreos;
}

} // namespace craw
