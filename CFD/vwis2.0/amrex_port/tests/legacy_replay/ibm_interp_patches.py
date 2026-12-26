"""Read-only diagnostics for the serial -imm 1 restart replay.

Build in a separate directory with build.py --ibm-interpolation-trace.
Emit the stencil used by the original solver, before any recovery, with its
original 1-based DMDA indices. The test consumes only ti=0, one fixed body.
"""

POINT = r'''                PetscPrintf(PETSC_COMM_WORLD,
                    "REPLAY_IBM_POINT %d %d %d %d %d %d %.17g %.17g "
                    "%.17g %.17g %.17g %d %d %d %.17g %d %d %d %.17g "
                    "%d %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                    static_cast<int>(ti), ibi, static_cast<int>(i), static_cast<int>(j),
                    static_cast<int>(k), ni, sb, sc, ibminfo->pmin.x, ibminfo->pmin.y, ibminfo->pmin.z,
                    ip1, jp1, kp1, sk1, ip2, jp2, kp2, sk2, ip3, jp3, kp3, sk3,
                    Ua.x, Ua.y, Ua.z, Uc.x, Uc.y, Uc.z);
'''

IBM_TRACE = {
    "ImmersedBoundary.C": (
        (
            "    IBMListNode *current;\n",
            '    replay_write_stage("ibm-before", ti, Ucat);\n'
            '    replay_write_local_stage("ibm-donors", ti, fda, lUcat);\n'
            '    replay_write_local_stage("ibm-tags", ti, da, lNvert);\n'
            '    replay_write_stage("ibm-flux-before", ti, Ucont);\n'
            "    IBMListNode *current;\n",
        ),
        (
            "                if (!d_movefsi && ((!d_rotatefsi ||!d_rotatefsi_noIBsearch) || \n",
            POINT + "                if (!d_movefsi && ((!d_rotatefsi ||!d_rotatefsi_noIBsearch) || \n",
        ),
        (
            "        DMDAVecRestoreArray(fda, Ucat, &ucat); \n",
            "        DMDAVecRestoreArray(fda, Ucat, &ucat); \n"
            '        replay_write_stage("ibm-interpolated", ti, Ucat);\n',
        ),
        (
            "        d_data->Contra2Cart();\n    }//tmp_end\n",
            '        replay_write_stage("ibm-flux", ti, Ucont);\n'
            "        d_data->Contra2Cart();\n"
            '        replay_write_stage("ibm-recovered", ti, Ucat);\n'
            "    }//tmp_end\n",
        ),
    ),
    "FlowSolver.C": (
        (
            '    replay_write_stage("flux-corrected", ti, Ucont);\n',
            '    replay_write_stage("flux-corrected", ti, Ucont);\n'
            '    replay_write_stage("velocity-corrected", ti, d_data->getUcat());\n',
        ),
    ),
}
