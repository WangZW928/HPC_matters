#include "AVWiSIBMCsv.H"

#include <AMReX_ParallelDescriptor.H>

#include <cerrno>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>

namespace avwis::ibm::app {

namespace {

// Distinguish C++ stream failures from errors reported through errno.
constexpr int format_error = -1;

} // namespace

Csv::Csv(Config const& config)
    : m_config(config),
      m_inlet(config.advance.inlet_velocity),
      m_force_scale(0.5*config.reference_area*m_inlet*m_inlet),
      m_radius(std::sqrt(config.reference_area/std::acos(-1.0))),
      m_file(nullptr,std::fclose)
{
    int error = 0;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        m_file.reset(std::fopen(config.output.c_str(),"wx"));
        if (!m_file) {
            error = errno ? errno : EIO;
        }
    }
    check_io(error,"create");
    write(nullptr);
}

void Csv::append(CsvRow const& row)
{
    write(&row);
}

void Csv::close()
{
    int error = 0;
    if (m_file && std::fclose(m_file.release()) != 0) {
        error = errno ? errno : EIO;
    }
    check_io(error,"close");
}

void Csv::write(CsvRow const* row)
{
    int error = 0;
    if (m_file) {
        try {
            std::ostringstream out;
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.imbue(std::locale::classic());
            out << std::setprecision(std::numeric_limits<double>::max_digits10);
            write_columns(out,row);
            auto const record = out.str();
            if (std::fputs(record.c_str(),m_file.get()) < 0 || std::fflush(m_file.get()) != 0) {
                error = errno ? errno : EIO;
            }
        } catch (...) {
            // Every rank must reach the broadcast even if formatting failed.
            error = format_error;
        }
    }
    check_io(error,"write");
}

void Csv::check_io(int error, char const* operation) const
{
    amrex::ParallelDescriptor::Bcast(&error,1,amrex::ParallelDescriptor::IOProcessorNumber());
    if (error == format_error) {
        throw std::runtime_error("Cannot format IBM CSV "+m_config.output);
    }
    if (error != 0) {
        throw std::runtime_error(std::string("Cannot ")+operation+" IBM CSV "+
                                 m_config.output+": "+std::strerror(error));
    }
}

void Csv::write_columns(std::ostream& out, CsvRow const* row) const
{
    // Use one configuration and one column-group order for the file's
    // header and every row. The header never evaluates a data writer.
    auto const columns = [&out,row](char const* header, auto const& write_values) {
        if (row) {
            write_values(*row);
        } else {
            out << header;
        }
    };
    auto const vector = [&out](Vec const& values) {
        for (double value : values) {
            out << ',' << value;
        }
    };
    auto const* loads = row ? &row->report.loads.at(row->body_index) : nullptr;
    double const drag = row ? loads->pressure_force[0]+loads->viscous_force[0] : 0;
    columns("step,time,position_x,position_y,position_z,velocity_x,velocity_y,velocity_z,"
            "fluid,forced,solid,newly_revealed,newly_covered,fallback_stencils,"
            "projection_iterations,initial_divergence,divergence,wall_flux_error,inlet_flux,outlet_flux,wetted_area,"
            "pressure_force_x,pressure_force_y,pressure_force_z,viscous_force_x,viscous_force_y,viscous_force_z,"
            "pressure_moment_x,pressure_moment_y,pressure_moment_z,viscous_moment_x,viscous_moment_y,viscous_moment_z,"
            "Cd,Cl",
            [&](CsvRow const& data) {
        auto position = m_config.moment_center;
        for (int d = 0; d < 3; ++d) {
            position[d] += data.motion.displacement[d];
        }
        out << data.step << ',' << data.time;
        vector(position);
        vector(data.motion.wall_velocity);

        auto const& flow = data.report.flow;
        auto const& projection = flow.projection;
        out << ',' << flow.fluid << ',' << flow.forced << ',' << flow.solid
            << ',' << flow.newly_revealed << ',' << flow.newly_covered << ',' << flow.fallback_stencils
            << ',' << projection.iterations << ',' << projection.initial_divergence << ',' << projection.divergence
            << ',' << projection.wall_flux_error << ',' << projection.inlet_flux << ',' << projection.outlet_flux
            << ',' << loads->area;
        vector(loads->pressure_force);
        vector(loads->viscous_force);
        vector(loads->pressure_moment);
        vector(loads->viscous_moment);
        double const lift = loads->pressure_force[1]+loads->viscous_force[1];
        out << ',' << drag/m_force_scale << ',' << lift/m_force_scale;
    });
    if (m_config.rotor.enabled) {
        char const* const header[] = {",rotor_angle,rotor_omega,torque_x",
                                      ",rotor_angle,rotor_omega,torque_y",
                                      ",rotor_angle,rotor_omega,torque_z"};
        int const axis = m_config.rotor.axis;
        double const torque = row ? loads->pressure_moment[axis]+loads->viscous_moment[axis] : 0;
        columns(header[axis],[&](CsvRow const& data) {
            out << ',' << data.shaft.rotor.angle << ',' << data.shaft.rotor.omega << ',' << torque;
        });
        if (m_config.vwis_kinematics) {
            columns(",rotor_wall_omega",[&](CsvRow const& data) {
                out << ',' << data.motion.rotor.omega;
            });
        }
        if (m_config.advance.rotor_shear_stages) {
            columns(",rotor_shear_predicted,rotor_shear_mirrored,rotor_shear_provisional,rotor_shear_projected",
                    [&](CsvRow const& data) {
                auto const& shear = data.report.flow.rotor_shear;
                if (!shear.recorded) throw std::logic_error("Missing IBM rotor shear stages");
                out << ',' << shear.predicted << ',' << shear.mirrored
                    << ',' << shear.provisional << ',' << shear.projected;
            });
        }
        if (axis == 0) {
            columns(",aero_power,torque_used,generator_power,tsr,Ct,Cp",[&](CsvRow const& data) {
                double const omega = data.shaft.rotor.omega;
                out << ',' << torque*omega << ',' << data.shaft.torque_used << ',' << data.shaft.generator_power
                    << ',' << omega*m_radius/m_inlet << ',' << drag/m_force_scale
                    << ',' << torque*omega/(m_force_scale*m_inlet);
            });
            if (m_config.shaft_applied_torque != 0) {
                columns(",shaft_applied_torque,shaft_applied_power",[&](CsvRow const& data) {
                    out << ',' << data.shaft.applied_torque << ',' << data.shaft.applied_power;
                });
            }
            if (m_config.shaft_iterations > 1) {
                columns(",shaft_iterations,shaft_residual",[&](CsvRow const& data) {
                    out << ',' << data.shaft.iterations << ',' << data.shaft.residual;
                });
            }
            if (m_config.shaft_trapezoidal) {
                columns(",shaft_previous_torque,shaft_torque_target",[&](CsvRow const& data) {
                    out << ',' << data.shaft.previous_torque << ',' << data.shaft.torque_target;
                });
            }
            if (m_config.shaft_aitken) {
                columns(",shaft_weight",[&](CsvRow const& data) {
                    out << ',' << data.shaft.weight;
                });
            }
        }
    }
    auto const& coupling = m_config.coupling;
    if (coupling) {
        columns(",fsi_iterations,fsi_residual,fsi_angle,fsi_omega",[&](CsvRow const& data) {
            out << ',' << data.report.iterations << ',' << data.report.residual
                << ',' << data.structure.angle << ',' << data.structure.omega;
        });
        if (coupling->legacy_force_scaling) {
            columns(",fsi_area_x,fsi_area_y,fsi_area_z",[&](CsvRow const& data) {
                vector(data.projected_area.value());
            });
        }
    }
    if (m_config.thin) {
        columns(",thin_faces,thin_forced",[&](CsvRow const& data) {
            out << ',' << data.report.flow.thin_faces << ',' << data.report.flow.thin_forced;
        });
    }
    if (m_config.load_scheme == LoadScheme::LegacyFaces) {
        columns(",native_raw_moment_x,native_raw_moment_y,native_raw_moment_z",[&](CsvRow const&) {
            for (int d = 0; d < 3; ++d) {
                out << ',' << -(loads->pressure_moment[d]+loads->viscous_moment[d]);
            }
        });
    }
    auto const& advance = m_config.advance;
    if (advance.legacy_regular) {
        columns(",regular_projected,regular_rejected_stencils,regular_raw_flux,regular_selected_area,"
                "regular_corrected_flux,regular_outlet_change,regular_net",[&](CsvRow const& data) {
            auto const& flow = data.report.flow;
            out << ',' << flow.regular_projected << ',' << flow.regular_rejected_stencils
                << ',' << flow.regular_raw_flux << ',' << flow.regular_selected_area
                << ',' << flow.regular_corrected_flux << ',' << flow.regular_outlet_change << ',' << flow.regular_net;
        });
    }
    if (advance.legacy_cn) {
        columns(",momentum_iterations,momentum_residual",[&](CsvRow const& data) {
            out << ',' << data.report.flow.momentum_iterations << ',' << data.report.flow.momentum_residual;
        });
    }
    if (advance.regular_translation != RegularTranslation::Disabled) {
        columns(",regular_native_replay",[&](CsvRow const&) {
            out << ',' << (advance.regular_translation == RegularTranslation::NativeReplay);
        });
    }
    if (coupling && coupling->structure.rotation_axis < 0) {
        columns(",fsi_q_residual_x,fsi_q_residual_y,fsi_q_residual_z"
                ",fsi_v_residual_x,fsi_v_residual_y,fsi_v_residual_z",[&](CsvRow const& data) {
            TranslationResidual const initial{};
            auto const& residual = data.step == 0 ? initial : data.report.translation_residuals.at(data.body_index);
            vector(residual.displacement);
            vector(residual.velocity);
        });
    }
    if (advance.momentum_budget) {
        columns(",momentum_budget_recorded"
                ",momentum_start_x,momentum_start_y,momentum_start_z"
                ",momentum_predicted_x,momentum_predicted_y,momentum_predicted_z"
                ",momentum_carried_x,momentum_carried_y,momentum_carried_z"
                ",momentum_contracted_x,momentum_contracted_y,momentum_contracted_z"
                ",momentum_implicit_x,momentum_implicit_y,momentum_implicit_z"
                ",momentum_projected_x,momentum_projected_y,momentum_projected_z",[&](CsvRow const& data) {
            auto const& budget = data.report.flow.momentum_budget;
            out << ',' << budget.recorded;
            vector(budget.start);
            vector(budget.predicted);
            vector(budget.carried);
            vector(budget.contracted);
            vector(budget.implicit);
            vector(budget.projected);
        });
    }
    if (advance.interface_reaction) {
        columns(",reaction_recorded"
                ",reaction_force_x,reaction_force_y,reaction_force_z"
                ",reaction_transport_x,reaction_transport_y,reaction_transport_z"
                ",reaction_pressure_x,reaction_pressure_y,reaction_pressure_z"
                ",reaction_constraint_x,reaction_constraint_y,reaction_constraint_z"
                ",reaction_geometry_x,reaction_geometry_y,reaction_geometry_z"
                ",reaction_boundary_x,reaction_boundary_y,reaction_boundary_z",[&](CsvRow const& data) {
            auto const& reaction = data.report.flow.reaction;
            out << ',' << reaction.recorded;
            vector(reaction.force);
            vector(reaction.transport);
            vector(reaction.pressure);
            vector(reaction.constraint);
            vector(reaction.geometry);
            vector(reaction.boundary);
        });
    }
    if (advance.rotor_reaction) {
        columns(
                ",rotor_reaction_recorded,rotor_reaction_torque,rotor_reaction_angular_before"
                ",rotor_reaction_angular_after,rotor_reaction_capacity,rotor_reaction_geometry"
                ",rotor_reaction_advection,rotor_reaction_diffusion,rotor_reaction_pressure"
                ",rotor_reaction_constraint,rotor_reaction_outer,rotor_reaction_interior"
                ",rotor_reaction_seam,rotor_reaction_boundary"
                ",rotor_reaction_constraint_wall,rotor_reaction_constraint_opened"
                ",rotor_reaction_constraint_persistent",[&](CsvRow const& data) {
            RotorReaction const initial{};
            auto const& r = data.step == 0 ? initial : data.report.flow.rotor_reaction;
            out << ',' << r.recorded << ',' << r.torque << ',' << r.angular_before
                << ',' << r.angular_after << ',' << r.capacity << ',' << r.geometry
                << ',' << r.advection << ',' << r.diffusion << ',' << r.pressure
                << ',' << r.constraint << ',' << r.outer << ',' << r.interior
                << ',' << r.seam << ',' << r.boundary << ',' << r.constraint_wall
                << ',' << r.constraint_opened << ',' << r.constraint_persistent;
        });
    }
    out << '\n';
}

} // namespace avwis::ibm::app
