//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file craw_gri.cpp
//! \brief Homogeneous CR-Alfven wave test for the craw module (gyroresonant interaction).
//! Every cell has the same state, so only the source terms act. Requires <units>.
//!
//! Inputs are physical (cgs-based) and are converted to code units here:
//!   vA      - Alfven speed, km/s (default 10)
//!   rho     - gas density, m_p cm^-3 (default 1)
//!   Pth     - gas thermal pressure over k_B, K cm^-3 (default 1.0e4), P_th = Pth k_B
//!   vx      - gas velocity along x1, km/s (default 0)
//!   ecB     - CR energy density in units of eps_B, E_c = ecB * eps_B (default 2)
//!             with eps_B = B^2/(8 pi), B = v_A sqrt(4 pi rho m_p)
//!   ewp     - forward wave energy in units of E_c, E_+ = ewp * E_c (default 1.0e-3)
//!   ewm     - backward wave energy in units of E_c, E_- = ewm * E_c (default 0)
//!   drift   - CR flux in units of v_A (E_c + P_c): f_c = drift * v_A * (E_c + P_c),
//!             P_c = (gamma_cr - 1) E_c (default 0)
//! The field is along x1.

#include <cmath>
#include <iostream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "craw/craw.hpp"
#include "units/units.hpp"
#include "pgen/pgen.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::CRAWGri
//! \brief Uniform gas, CR energy, wave energies and CR flux (see file header)

void ProblemGenerator::CRAWGri(ParameterInput *pin, const bool restart) {
  if (restart) return;

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pcraw == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "craw_gri requires a <craw> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  if (pmbp->punit == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "craw_gri requires a <units> block" << std::endl;
    exit(EXIT_FAILURE);
  }
  units::Units *pu = pmbp->punit;
  const Real m_p = 1.67262192e-24;   // g
  const Real k_B = 1.380649e-16;     // erg/K

  // inputs, physical units
  Real vA_kms = pin->GetOrAddReal("problem", "vA", 10.0);
  Real rho_mp = pin->GetOrAddReal("problem", "rho", 1.0);
  Real Pth_over_kB = pin->GetOrAddReal("problem", "Pth", 1.0e4);  // K cm^-3
  Real vx_kms = pin->GetOrAddReal("problem", "vx", 0.0);
  Real ecB = pin->GetOrAddReal("problem", "ecB", 2.0);
  Real ewp_ratio = pin->GetOrAddReal("problem", "ewp", 1.0e-3);
  Real ewm_ratio = pin->GetOrAddReal("problem", "ewm", 0.0);
  Real drift = pin->GetOrAddReal("problem", "drift", 0.0);

  // gas in cgs
  Real rho_cgs = rho_mp*m_p;
  Real vA_cgs = vA_kms*1.0e5;
  Real B_cgs = vA_cgs*std::sqrt(4.0*M_PI*rho_cgs);
  Real eB_cgs = B_cgs*B_cgs/(8.0*M_PI);

  // gas in code units. Field: magnetic pressure B^2/2 in code pressure units (Heaviside-
  // Lorentz), so B_HL = B_cgs/sqrt(4 pi P_unit). Thermal pressure from the input Pth/k_B in
  // K cm^-3: P_th [erg cm^-3] = (Pth/k_B) k_B = Pth * k_B, then divided by the pressure unit.
  Real rho = rho_cgs/pu->density_cgs();
  Real pgas = Pth_over_kB*k_B/pu->pressure_cgs();
  Real bx = B_cgs/std::sqrt(4.0*M_PI*pu->pressure_cgs());
  Real vx = vx_kms*pu->km_s();
  Real by = 0.0;

  // CR and waves in code units (energy density in code units shares the pressure unit)
  Real gamma_c = pmbp->pcraw->gamma_cr;
  Real ec = ecB*eB_cgs/pu->pressure_cgs();
  Real ewp = ewp_ratio*eB_cgs/pu->pressure_cgs();
  Real ewm = ewm_ratio*eB_cgs/pu->pressure_cgs();
  // constant kappa (set in <craw>): each wave family has its own prescribed energy.
  // With kappa disabled, preserve the <problem>/ewp and <problem>/ewm initial ratios.
  Real wfloor = pmbp->pcraw->pcreos->eos_data.wfloor;
  if (pmbp->pcraw->kappa_plus_code > 0.0 || pmbp->pcraw->kappa_minus_code > 0.0) {
    Real chi_code = pmbp->pcraw->chi_coef/B_cgs;
    if (pmbp->pcraw->kappa_plus_code > 0.0 && chi_code > 0.0) {
      ewp = fmax(1.0/(3.0*pmbp->pcraw->kappa_plus_code*chi_code), wfloor);
    } else {
      ewp = wfloor;
    }
    if (pmbp->pcraw->kappa_minus_code > 0.0 && chi_code > 0.0) {
      ewm = fmax(1.0/(3.0*pmbp->pcraw->kappa_minus_code*chi_code), wfloor);
    } else {
      ewm = wfloor;
    }
  }
  Real vA = vA_kms*pu->km_s();
  Real pc = (gamma_c - 1.0)*ec;
  Real fc = drift*vA*(ec + pc);

  // capture variables for the kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  int nmb = pmbp->nmb_thispack;
  auto &u0 = pmbp->pcraw->u0;

  // CR and waves: uniform values on craw's u0
  par_for("pgen_gri_cr", DevExeSpace(), 0, (nmb-1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    u0(m,craw::ICRE,k,j,i) = ec;
    u0(m,craw::ICRF,k,j,i) = fc;
    u0(m,craw::IAWP,k,j,i) = ewp;
    u0(m,craw::IAWM,k,j,i) = ewm;
  });

  // gas: uniform primitives, then the EOS builds the conserved state
  auto &mhd = *pmbp->pmhd;
  auto &w0 = mhd.w0;
  auto &b0 = mhd.b0;
  auto &bcc0 = mhd.bcc0;
  auto &u0_mhd = mhd.u0;
  Real gam = mhd.peos->eos_data.gamma;
  Real gm1 = gam - 1.0;

  par_for("pgen_gri_gas", DevExeSpace(), 0, (nmb-1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    w0(m,IDN,k,j,i) = rho;
    w0(m,IVX,k,j,i) = vx;
    w0(m,IVY,k,j,i) = 0.0;
    w0(m,IVZ,k,j,i) = 0.0;
    w0(m,IEN,k,j,i) = pgas/gm1;  // primitive IEN is internal energy
    bcc0(m,IBX,k,j,i) = bx;
    bcc0(m,IBY,k,j,i) = by;
    bcc0(m,IBZ,k,j,i) = 0.0;
    b0.x1f(m,k,j,i) = bx;
    if (i == ie) { b0.x1f(m,k,j,i+1) = bx; }
    b0.x2f(m,k,j,i) = by;
    if (j == je) { b0.x2f(m,k,j+1,i) = by; }
  });
  mhd.peos->PrimToCons(w0, bcc0, u0_mhd, is, ie, js, je, ks, ke);

  return;
}
