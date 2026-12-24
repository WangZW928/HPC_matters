#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <iomanip>
#include <iostream>
#include "projection.hpp"
#include "moving.hpp"

int main(int argc,char** argv) {
    amrex::Initialize(argc,argv);
    int status=0;
    try {
        dec::require(amrex::ParallelDescriptor::NProcs()==1,"single rank only");
        std::string mode;
        amrex::ParmParse().get("mode",mode);
        std::cout<<std::setprecision(12);
        if (mode=="static") {
            std::cout<<"n,block,cells,area_error,mask_area_error,min_fraction,adjoint,first_flux,first_div,net_flux,div_max,E_init,E_end,p_l2,q_hodge\n";
            double e=dec::stationary(16,8);
            for (int n:{32,64,128}) {
                double next=dec::stationary(n,16);
                dec::require(next<e,"pressure refinement");
                e=next;
            }
            dec::require(std::abs(dec::stationary(128,27)-e)<1e-11,"box decomposition");
        } else {
            dec::require(mode=="moving","invalid mode");
            std::cout<<"n,steps,dx,dy,transitions,global,sweep_max,balance_max,frozen_max\n";
            for (int steps:{4,8,16}) dec::moving(32,steps,{0.21,0.073});
            dec::moving(64,16,{-0.13,0});
        }
    } catch (const std::exception& error) {
        std::cerr<<error.what()<<'\n';
        status=1;
    }
    amrex::Finalize();
    return status;
}
