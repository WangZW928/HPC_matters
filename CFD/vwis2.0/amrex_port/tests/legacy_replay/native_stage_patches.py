"""Read-only trace calls inserted into staged legacy channel translation units.

The first advance has ti=0. Native restart-file writing skips that advance,
so the end-of-step pressure and flux are captured independently of WriteData.
"""

TRACE_PATCHES = {
    "FlowSolver.C": (
        (
            "    //Compute RHS_o\n",
            '    replay_write_stage("velocity-old", ti, d_data->getUcat());\n'
            '    replay_write_local_stage("velocity-local-old", ti, fda, d_data->getlUcat());\n'
            "    //Compute RHS_o\n",
        ),
        (
            "    d_rhs->CalculatePressureGradient();\n",
            "    d_rhs->CalculatePressureGradient();\n"
            '    replay_write_stage("rhs-old", ti, d_data->getRhs_o());\n'
            '    replay_write_stage("dp-old", ti, d_data->getDp());\n',
        ),
        (
            "    d_data->Contra2Cart();\n",
            "    d_data->Contra2Cart();\n"
            '    replay_write_stage("pressure", ti, d_data->getP());\n'
            '    replay_write_stage("flux-corrected", ti, Ucont);\n',
        ),
    ),
    "Integrator.C": (
        (
            "    SNESSolve(d_snes, PETSC_NULL, U);\n",
            "    SNESSolve(d_snes, PETSC_NULL, U);\n"
            '    replay_write_stage("predictor-snes", ti, U);\n',
        ),
        (
            "    d_bcs->FormBcs(ti, 1);\n",
            '    replay_write_stage("predictor-clipped", ti, Ucont);\n'
            "    d_bcs->FormBcs(ti, 1);\n",
        ),
    ),
    "PoissonSolver.C": (
        (
            "    PoissonRHS2_hypre(d_Vec_p_rhs, d_p_global_begin);\n",
            '    replay_write_stage("predictor-repaired", ti, d_data->getUcont());\n'
            "    PoissonRHS2_hypre(d_Vec_p_rhs, d_p_global_begin);\n",
        ),
        (
            "    SolvePoisson(ti);\n",
            "    SolvePoisson(ti);\n"
            '    replay_write_stage("phi", ti, d_Phi);\n',
        ),
    ),
}


TIME_COEFFICIENT = (
    "    PetscReal getTimeCoeff() {return 1.0;}\n",
    "    PetscReal getTimeCoeff() {return d_replay_time_coefficient;}\n"
    "    void setReplayTimeCoeff(PetscReal value) {d_replay_time_coefficient = value;}\n"
    "private:\n"
    "    PetscReal d_replay_time_coefficient = 1.0;\n"
    "public:\n",
)

TIME_PATCHES = {
    "FlowSolver.C": (
        (
            "    //Calculate the Minimum Dt\n    d_integrate->CalculateMinimumDt();\n",
            "@SET_COEFFICIENT@"
            "    //Calculate the Minimum Dt\n"
            "    PetscReal const cfl_dt = d_integrate->CalculateMinimumDt();\n"
            "    PetscReal const dt = d_data->getDt();\n"
            "    PetscReal const coeff = d_data->getTimeCoeff();\n"
            '    PetscPrintf(PETSC_COMM_WORLD, "REPLAY_TIME ti=%d dt=%.17g st=%.17g "\n'
            '                "coefficient=%.17g cfl_dt=%.17g velocity_time=%.17g pressure_time=%.17g\\n",\n'
            "                static_cast<int>(ti), dt, d_data->getSt(), coeff, cfl_dt,\n"
            "                (ti + 1) * dt, (ti + (coeff == 1 ? 0.5 : 1.0)) * dt);\n"
            '    replay_write_stage("flux-old", ti, d_data->getUcont_o());\n'
            "    if (coeff == 1.5)\n"
            '        replay_write_stage("flux-older", ti, d_data->getUcont_rm1());\n',
        ),
        (
            '    replay_write_stage("flux-corrected", ti, Ucont);\n',
            '    replay_write_stage("flux-corrected", ti, Ucont);\n'
            '    replay_write_stage("velocity-corrected", ti, d_data->getUcat());\n',
        ),
    ),
    "Integrator.C": (
        (
            '    replay_write_stage("predictor-snes", ti, U);\n',
            '    replay_write_stage("predictor-snes", ti, U);\n'
            "    replay_observe_snes_function(d_snes, ti);\n",
        ),
    ),
}
