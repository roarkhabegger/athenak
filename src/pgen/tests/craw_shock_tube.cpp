//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file craw_shock_tube.cpp
//! \brief 1-D shock tube for the craw module (cosmic rays + Alfven waves on an MHD fluid).
//! Code units only (no <units> block). The shock is along x1.
//!
//! The interface sits at x1 = xshock (default 0). Left state: x1 < xshock. Right state:
//! x1 >= xshock. Suffix l = left, r = right.
//!
//! Per side:
//!   rhol, rhor   - density
//!   pgasl, pgasr - gas thermal pressure
//!   vxl,  vxr    - velocity along x1 (default 0)
//!   bxl,  bxr    - field along x1 (default 0)
//!   byl,  byr    - field along x2 (default 0)
//!   pcl,  pcr    - CR pressure P_c (default 0); converted to E_c = P_c/(gamma_cr - 1)
//!   ewpl, ewpr   - forward Alfven wave energy E_+ (default 0)
//!   ewml, ewmr   - backward Alfven wave energy E_- (default 0)
//!
//! CR flux, set from each side's own state:
//!   f_c = v_A(E_c+P_c), with v_A = Bx/sqrt(rho), P_c = (gamma_cr-1)E_c
//! with P_c from the CRAW CR EOS.
//!
//! Note: bxl and bxr may differ, but a jump in Bx across the interface breaks div B = 0.
//! The solver keeps one face value of Bx per interface and does not correct the jump.

#include <cmath>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "craw/craw.hpp"
#include "pgen/pgen.hpp"
#include "mhd/mhd.hpp"
#include "eos/eos.hpp"

namespace {

//----------------------------------------------------------------------------------------
//! \struct CRAWShockState
//! \brief gas, CR and wave state on one side of the interface

struct CRAWShockState {
  Real rho, vx, pgas, bx, by;  // gas
  Real ec, ewp, ewm, fc;       // CR energy, wave energies, CR flux
};

//----------------------------------------------------------------------------------------
//! \fn ReadShockState
//! \brief read one side's inputs (suffix s = "l" or "r"), and set its CR flux

CRAWShockState ReadShockState(ParameterInput *pin, const std::string &s,
                              const CREOS_Data &creos,
                              MeshBlockPack *pmbp) {
  CRAWShockState st;
  st.rho  = pin->GetReal("problem", "rho" + s);
  st.pgas = pin->GetReal("problem", "pgas" + s);
  st.vx   = pin->GetOrAddReal("problem", "vx" + s, 0.0);
  st.bx   = pin->GetOrAddReal("problem", "bx" + s, 0.0);
  st.by   = pin->GetOrAddReal("problem", "by" + s, 0.0);
  // input is the CR pressure; the evolved variable is the CR energy density
  Real pc = pin->GetOrAddReal("problem", "pc" + s, 0.0);
  st.ec   = pc/(creos.gamma_cr - 1.0);
  st.ewp  = pin->GetOrAddReal("problem", "ewp" + s, 0.0);
  st.ewm  = pin->GetOrAddReal("problem", "ewm" + s, 0.0);

  // CR flux: module constant vA when enabled; otherwise local B/sqrt(rho).
  craw::CosmicRayAW *pcraw = pmbp->pcraw;
  Real va = st.bx/std::sqrt(st.rho);
  Real Pc = creos.CRPressure(st.ec);
  st.fc = va*(st.ec + Pc);

  // Constant-kappa mode initializes both wave families everywhere.  A disabled
  // family or field-free state remains at the positive wave floor, never zero.
  st.ewp = creos.wfloor;
  st.ewm = creos.wfloor;
  Real chi = pcraw->chi;
  if (chi > 0.0) {
    if (pcraw->kappa_plus_code > 0.0) {
      st.ewp = fmax(1.0/(3.0*pcraw->kappa_plus_code*chi), creos.wfloor);
    }
    if (pcraw->kappa_minus_code > 0.0) {
      st.ewm = fmax(1.0/(3.0*pcraw->kappa_minus_code*chi), creos.wfloor);
    }
  }
  return st;
}

} // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::CRAWShockTube
//! \brief 1-D shock tube with CR energy, wave energies and CR flux on each side

void ProblemGenerator::CRAWShockTube(ParameterInput *pin, const bool restart) {
  if (restart) return;

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  Real xshock = pin->GetOrAddReal("problem", "xshock", 0.0);

  // per-side states. The CR flux is computed from each side's own state.
  const CREOS_Data &creos = pmbp->pcraw->pcreos->eos_data;
  CRAWShockState sl = ReadShockState(pin, "l", creos, pmbp);
  CRAWShockState sr = ReadShockState(pin, "r", creos, pmbp);

  // capture variables for the kernels
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  int nx1 = indcs.nx1;
  int nmb = pmbp->nmb_thispack;
  auto &size = pmbp->pmb->mb_size;

  // CR and waves: values from each side, selected by the cell centre relative to xshock
  auto &u0 = pmbp->pcraw->u0;
  par_for("pgen_crawst_cr", DevExeSpace(), 0, (nmb-1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x = CellCenterX(i-is, nx1, x1min, x1max);
    bool left = (x < xshock);

    u0(m,craw::ICRE,k,j,i) = left ? sl.ec  : sr.ec;
    u0(m,craw::ICRF,k,j,i) = left ? sl.fc  : sr.fc;
    u0(m,craw::IAWP,k,j,i) = left ? sl.ewp : sr.ewp;
    u0(m,craw::IAWM,k,j,i) = left ? sl.ewm : sr.ewm;
  });

  // gas: primitives on each side, then the EOS builds the conserved state
  auto &mhd = *pmbp->pmhd;
  auto &w0 = mhd.w0;
  auto &b0 = mhd.b0;
  auto &bcc0 = mhd.bcc0;
  auto &u0_mhd = mhd.u0;
  Real gm1 = mhd.peos->eos_data.gamma - 1.0;

  par_for("pgen_crawst_gas", DevExeSpace(), 0, (nmb-1), ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x = CellCenterX(i-is, nx1, x1min, x1max);
    bool left = (x < xshock);

    w0(m,IDN,k,j,i) = left ? sl.rho  : sr.rho;
    w0(m,IVX,k,j,i) = left ? sl.vx   : sr.vx;
    w0(m,IVY,k,j,i) = 0.0;
    w0(m,IVZ,k,j,i) = 0.0;
    w0(m,IEN,k,j,i) = (left ? sl.pgas : sr.pgas)/gm1;  // primitive IEN is internal energy

    Real bx = left ? sl.bx : sr.bx;
    Real by = left ? sl.by : sr.by;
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
