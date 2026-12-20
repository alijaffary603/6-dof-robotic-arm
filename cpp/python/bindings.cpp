// Python bindings for the C++ robotics core: robot_assistant._core
//
// The boundary converts numpy arrays to the core's fixed-capacity types after checking sizes,
// so a wrong-sized array raises ValueError instead of corrupting memory.

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <optional>
#include <string>

#include "rac/board_link.hpp"
#include "rac/control_core.hpp"
#include "rac/esp32_hardware.hpp"
#include "rac/runtime.hpp"
#if defined(RAC_HAVE_FAKE_BOARD)
#include "rac/fake_board.hpp"
#endif
#include "rac/fault_monitor.hpp"
#include "rac/ik.hpp"
#include "rac/kinematics.hpp"
#include "rac/motion_limiter.hpp"
#include "rac/robot_state.hpp"
#include "rac/safety_shield.hpp"
#include "rac/rotation.hpp"

namespace py = pybind11;
using namespace pybind11::literals;

namespace {

rac::JointVector to_joints(const rac::ArmModel& model, const Eigen::Ref<const Eigen::VectorXd>& q) {
  if (q.size() != model.dof()) {
    throw py::value_error("expected " + std::to_string(model.dof()) + " joint angles, got " + std::to_string(q.size()));
  }
  return rac::JointVector(q);
}

Eigen::Matrix4d to_matrix(const rac::Pose& p) { return p.matrix(); }

rac::JointVector to_vector(const Eigen::Ref<const Eigen::VectorXd>& v, Eigen::Index n, const char* what) {
  if (v.size() != n) {
    throw py::value_error(std::string(what) + ": expected " + std::to_string(n) + " values, got " +
                          std::to_string(v.size()));
  }
  return rac::JointVector(v);
}

using VecRef = Eigen::Ref<const Eigen::VectorXd>;

rac::Measurement make_measurement(double stamp, const VecRef& position, const VecRef& velocity, const VecRef& load,
                                  const VecRef& temperature_c, const VecRef& voltage_v, const VecRef& current_a,
                                  const std::vector<int>& status, const std::vector<bool>& valid) {
  const Eigen::Index n = position.size();
  if (n < 1 || n > rac::kMaxDof) throw py::value_error("bad number of joints");
  for (const auto* v : {&velocity, &load, &temperature_c, &voltage_v, &current_a}) {
    if (v->size() != n) throw py::value_error("all per-joint arrays must have the same length");
  }
  if (status.size() != static_cast<std::size_t>(n) || valid.size() != static_cast<std::size_t>(n)) {
    throw py::value_error("status and valid must have one entry per joint");
  }
  rac::Measurement m;
  m.stamp = stamp;
  m.dof = static_cast<int>(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    const auto k = static_cast<std::size_t>(i);
    m.joints[k] = {position[i], velocity[i], load[i], temperature_c[i], voltage_v[i], current_a[i],
                   static_cast<std::uint8_t>(status[k]), valid[k]};
  }
  return m;
}

rac::HumanObservation make_human(const std::optional<Eigen::MatrixXd>& points, double timestamp) {
  rac::HumanObservation h;
  if (points) {
    if (points->cols() != 3 || points->rows() > rac::kMaxHumanPoints) {
      throw py::value_error("human points must be (k, 3) with k <= " + std::to_string(rac::kMaxHumanPoints));
    }
    h.points = *points;
    h.timestamp = timestamp;
  }
  return h;
}

rac::JointVector any_joint_vector(const Eigen::Ref<const Eigen::VectorXd>& v) {
  if (v.size() < 1 || v.size() > rac::kMaxDof) {
    throw py::value_error("expected 1.." + std::to_string(rac::kMaxDof) + " joints, got " + std::to_string(v.size()));
  }
  return rac::JointVector(v);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "C++ robotics core: kinematics and inverse kinematics";
  m.attr("MAX_DOF") = rac::kMaxDof;

  py::class_<rac::JointSpec>(m, "JointSpec")
      .def(py::init([](std::string name, const rac::Vec3& origin, const rac::Vec3& axis, double lower, double upper) {
             return rac::JointSpec{std::move(name), origin, axis, lower, upper};
           }),
           "name"_a, "origin"_a, "axis"_a, "lower"_a, "upper"_a)
      .def_readonly("name", &rac::JointSpec::name)
      .def_readonly("origin", &rac::JointSpec::origin)
      .def_readonly("axis", &rac::JointSpec::axis)
      .def_readonly("lower", &rac::JointSpec::lower)
      .def_readonly("upper", &rac::JointSpec::upper);

  py::class_<rac::ArmModel>(m, "ArmModel")
      .def(py::init<std::vector<rac::JointSpec>, const rac::Vec3&>(), "joints"_a, "tool_offset"_a)
      .def_property_readonly("dof", &rac::ArmModel::dof)
      .def_property_readonly("joints", &rac::ArmModel::joints)
      .def_property_readonly("tool_offset", &rac::ArmModel::tool_offset)
      .def_property_readonly("lower", [](const rac::ArmModel& a) { return Eigen::VectorXd(a.lower()); })
      .def_property_readonly("upper", [](const rac::ArmModel& a) { return Eigen::VectorXd(a.upper()); })
      .def(
          "clamp",
          [](const rac::ArmModel& a, const Eigen::Ref<const Eigen::VectorXd>& q, double margin) {
            return Eigen::VectorXd(a.clamp(to_joints(a, q), margin));
          },
          "q"_a, "margin"_a = 0.0)
      .def(
          "within_limits",
          [](const rac::ArmModel& a, const Eigen::Ref<const Eigen::VectorXd>& q, double tol) {
            return a.within_limits(to_joints(a, q), tol);
          },
          "q"_a, "tol"_a = 1e-9)
      .def(
          "frames",
          [](const rac::ArmModel& a, const Eigen::Ref<const Eigen::VectorXd>& q) {
            const rac::Frames f = a.frames(to_joints(a, q));
            py::array_t<double> out({static_cast<py::ssize_t>(f.count), py::ssize_t{4}, py::ssize_t{4}});
            auto v = out.mutable_unchecked<3>();
            for (int k = 0; k < f.count; ++k) {
              const Eigen::Matrix4d M = f.pose[static_cast<std::size_t>(k)].matrix();
              for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                  v(k, r, c) = M(r, c);
                }
              }
            }
            return out;
          },
          "q"_a, "World transforms of every joint frame, then the tool: shape (dof + 1, 4, 4).")
      .def(
          "fk", [](const rac::ArmModel& a, const Eigen::Ref<const Eigen::VectorXd>& q) { return to_matrix(a.fk(to_joints(a, q))); },
          "q"_a, "4x4 world pose of the tool.")
      .def(
          "points",
          [](const rac::ArmModel& a, const Eigen::Ref<const Eigen::VectorXd>& q) {
            return Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>(a.points(to_joints(a, q)));
          },
          "q"_a, "World positions of every joint, then the tool: shape (dof + 1, 3).")
      .def(
          "jacobian",
          [](const rac::ArmModel& a, const Eigen::Ref<const Eigen::VectorXd>& q) {
            return Eigen::MatrixXd(a.jacobian(to_joints(a, q)));
          },
          "q"_a, "Geometric Jacobian at the tool, shape (6, dof).");

  py::enum_<rac::OrientationMode>(m, "OrientationMode")
      .value("NONE", rac::OrientationMode::kNone)
      .value("FULL", rac::OrientationMode::kFull)
      .value("AXIS", rac::OrientationMode::kAxis);

  py::class_<rac::IkOptions>(m, "IkOptions")
      .def(py::init<>())
      .def_readwrite("position_tolerance", &rac::IkOptions::position_tolerance)
      .def_readwrite("orientation_tolerance", &rac::IkOptions::orientation_tolerance)
      .def_readwrite("max_iterations", &rac::IkOptions::max_iterations)
      .def_readwrite("damping", &rac::IkOptions::damping)
      .def_readwrite("max_step", &rac::IkOptions::max_step)
      .def_readwrite("orientation_weight", &rac::IkOptions::orientation_weight)
      .def_readwrite("restarts", &rac::IkOptions::restarts)
      .def_readwrite("seed", &rac::IkOptions::seed);

  py::class_<rac::IkResult>(m, "IkResult")
      .def_property_readonly("q", [](const rac::IkResult& r) { return Eigen::VectorXd(r.q); })
      .def_readonly("success", &rac::IkResult::success)
      .def_readonly("position_error", &rac::IkResult::position_error)
      .def_readonly("orientation_error", &rac::IkResult::orientation_error)
      .def_readonly("iterations", &rac::IkResult::iterations)
      .def_readonly("min_singular_value", &rac::IkResult::min_singular_value);

  m.def(
      "solve_ik",
      [](const rac::ArmModel& model, const rac::Vec3& position, const Eigen::Ref<const Eigen::VectorXd>& seed,
         std::optional<rac::Mat3> rotation, std::optional<rac::Vec3> axis, const rac::IkOptions& options) {
        if (rotation && axis) {
          throw py::value_error("pass rotation or axis, not both");
        }
        rac::IkTarget target;
        target.position = position;
        if (rotation) {
          target.mode = rac::OrientationMode::kFull;
          target.rotation = *rotation;
        } else if (axis) {
          target.mode = rac::OrientationMode::kAxis;
          target.axis = *axis;
        }
        const rac::JointVector q0 = to_joints(model, seed);
        py::gil_scoped_release release;  // pure C++ from here: let other Python threads run
        return rac::solve_ik(model, target, q0, options);
      },
      "model"_a, "position"_a, "seed"_a, "rotation"_a = py::none(), "axis"_a = py::none(), "options"_a = rac::IkOptions{});

  m.def("log_so3", &rac::log_so3, "R"_a);
  m.def("rotation_error", &rac::rotation_error, "current"_a, "target"_a);

  // ---- Stage 2: robot state machine, fault monitor, motion limiter

  py::enum_<rac::RobotState>(m, "RobotState")
      .value("DISABLED", rac::RobotState::kDisabled)
      .value("ENABLING", rac::RobotState::kEnabling)
      .value("READY", rac::RobotState::kReady)
      .value("ACTIVE", rac::RobotState::kActive)
      .value("HOLDING", rac::RobotState::kHolding)
      .value("FAULT", rac::RobotState::kFault)
      .value("ESTOP", rac::RobotState::kEStop)
      .def("__str__", [](rac::RobotState s) { return std::string(rac::to_string(s)); });

  py::enum_<rac::RobotEvent>(m, "RobotEvent")
      .value("ENABLE", rac::RobotEvent::kEnable)
      .value("ENABLED", rac::RobotEvent::kEnabled)
      .value("DISABLE", rac::RobotEvent::kDisable)
      .value("START", rac::RobotEvent::kStart)
      .value("HOLD", rac::RobotEvent::kHold)
      .value("RESUME", rac::RobotEvent::kResume)
      .value("STOP", rac::RobotEvent::kStop)
      .value("ACKNOWLEDGE", rac::RobotEvent::kAcknowledge)
      .value("ESTOP_PRESSED", rac::RobotEvent::kEStopPressed)
      .value("ESTOP_RELEASED", rac::RobotEvent::kEStopReleased)
      .def("__str__", [](rac::RobotEvent e) { return std::string(rac::to_string(e)); });

  py::class_<rac::StateMachine>(m, "StateMachine")
      .def(py::init<>())
      .def_property_readonly("state", &rac::StateMachine::state)
      .def_property_readonly("faults", &rac::StateMachine::faults)
      .def("handle", &rac::StateMachine::handle, "event"_a)
      .def("set_faults", &rac::StateMachine::set_faults, "mask"_a)
      .def_property_readonly("motion_allowed", &rac::StateMachine::motion_allowed)
      .def_property_readonly("torque_wanted", &rac::StateMachine::torque_wanted);

  py::module_ f = m.def_submodule("fault", "Fault bits (FaultReport.mask)");
  f.attr("NON_FINITE") = rac::fault::kNonFinite;
  f.attr("STALE") = rac::fault::kStale;
  f.attr("MISSING_SERVO") = rac::fault::kMissingServo;
  f.attr("JUMP") = rac::fault::kJump;
  f.attr("OUT_OF_RANGE") = rac::fault::kOutOfRange;
  f.attr("TRACKING") = rac::fault::kTracking;
  f.attr("OVER_TEMPERATURE") = rac::fault::kOverTemperature;
  f.attr("OVER_CURRENT") = rac::fault::kOverCurrent;
  f.attr("UNDER_VOLTAGE") = rac::fault::kUnderVoltage;
  f.attr("OVER_VOLTAGE") = rac::fault::kOverVoltage;
  f.attr("SERVO_ERROR") = rac::fault::kServoError;
  f.attr("COMMAND_TIMEOUT") = rac::fault::kCommandTimeout;
  f.attr("SOFT_STOP") = rac::fault::kSoftStop;
  f.def("describe", &rac::fault::describe, "mask"_a);

  py::class_<rac::FaultLimits>(m, "FaultLimits")
      .def(py::init<>())
      .def_readwrite("stale_after", &rac::FaultLimits::stale_after)
      .def_readwrite("missing_cycles", &rac::FaultLimits::missing_cycles)
      .def_readwrite("max_plausible_speed", &rac::FaultLimits::max_plausible_speed)
      .def_readwrite("jump_tolerance", &rac::FaultLimits::jump_tolerance)
      .def_readwrite("range_margin", &rac::FaultLimits::range_margin)
      .def_readwrite("max_tracking_error", &rac::FaultLimits::max_tracking_error)
      .def_readwrite("max_temperature_c", &rac::FaultLimits::max_temperature_c)
      .def_readwrite("max_current_a", &rac::FaultLimits::max_current_a)
      .def_readwrite("min_voltage_v", &rac::FaultLimits::min_voltage_v)
      .def_readwrite("max_voltage_v", &rac::FaultLimits::max_voltage_v)
      .def_readwrite("slow_fault_cycles", &rac::FaultLimits::slow_fault_cycles)
      .def_readwrite("servo_status_mask", &rac::FaultLimits::servo_status_mask);

  py::class_<rac::FaultReport>(m, "FaultReport")
      .def_readonly("mask", &rac::FaultReport::mask)
      .def_property_readonly("per_joint", [](const rac::FaultReport& r) {
        return std::vector<std::uint32_t>(r.per_joint.begin(), r.per_joint.end());
      })
      .def("any", &rac::FaultReport::any)
      .def("__str__", [](const rac::FaultReport& r) { return rac::fault::describe(r.mask); });

  py::class_<rac::FaultMonitor>(m, "FaultMonitor")
      .def(py::init([](const rac::FaultLimits& limits, const Eigen::Ref<const Eigen::VectorXd>& lower,
                       const Eigen::Ref<const Eigen::VectorXd>& upper) {
             return rac::FaultMonitor(limits, any_joint_vector(lower), any_joint_vector(upper));
           }),
           "limits"_a, "lower"_a, "upper"_a)
      .def(
          "check",
          [](rac::FaultMonitor& self, double stamp, const VecRef& position, const VecRef& velocity, const VecRef& load,
             const VecRef& temperature_c, const VecRef& voltage_v, const VecRef& current_a,
             const std::vector<int>& status, const std::vector<bool>& valid, std::optional<Eigen::VectorXd> q_reference,
             double now) {
            const rac::Measurement m =
                make_measurement(stamp, position, velocity, load, temperature_c, voltage_v, current_a, status, valid);
            rac::JointVector ref;
            if (q_reference) ref = to_vector(*q_reference, position.size(), "q_reference");
            return self.check(m, q_reference ? &ref : nullptr, now);
          },
          "stamp"_a, "position"_a, "velocity"_a, "load"_a, "temperature_c"_a, "voltage_v"_a, "current_a"_a,
          "status"_a, "valid"_a, "q_reference"_a, "now"_a)
      .def("reset", &rac::FaultMonitor::reset);

  py::class_<rac::MotionLimiter>(m, "MotionLimiter")
      .def(py::init([](const Eigen::Ref<const Eigen::VectorXd>& v, const Eigen::Ref<const Eigen::VectorXd>& a,
                       const Eigen::Ref<const Eigen::VectorXd>& j) {
             return rac::MotionLimiter(any_joint_vector(v), any_joint_vector(a), any_joint_vector(j));
           }),
           "max_velocity"_a, "max_acceleration"_a, "max_jerk"_a)
      .def(
          "reset",
          [](rac::MotionLimiter& self, const Eigen::Ref<const Eigen::VectorXd>& q) {
            self.reset(to_vector(q, self.dof(), "q"));
          },
          "q"_a)
      .def(
          "sync",
          [](rac::MotionLimiter& self, const Eigen::Ref<const Eigen::VectorXd>& q,
             const Eigen::Ref<const Eigen::VectorXd>& velocity) {
            self.sync(to_vector(q, self.dof(), "q"), to_vector(velocity, self.dof(), "velocity"));
          },
          "q"_a, "velocity"_a)
      .def(
          "step",
          [](rac::MotionLimiter& self, const Eigen::Ref<const Eigen::VectorXd>& target, double dt) {
            if (!(dt > 0.0)) throw py::value_error("dt must be positive");
            return Eigen::VectorXd(self.step(to_vector(target, self.dof(), "target"), dt));
          },
          "target"_a, "dt"_a)
      .def_property_readonly("position", [](const rac::MotionLimiter& s) { return Eigen::VectorXd(s.position()); })
      .def_property_readonly("velocity", [](const rac::MotionLimiter& s) { return Eigen::VectorXd(s.velocity()); })
      .def_property_readonly("acceleration",
                             [](const rac::MotionLimiter& s) { return Eigen::VectorXd(s.acceleration()); })
      .def_static("landing_tolerance", &rac::MotionLimiter::landing_tolerance, "max_jerk"_a, "dt"_a);

  // ---- Stage 3: safety shield

  py::class_<rac::ShieldConfig>(m, "ShieldConfig")
      .def(py::init<>())
      .def_readwrite("stop_distance", &rac::ShieldConfig::stop_distance)
      .def_readwrite("slow_distance", &rac::ShieldConfig::slow_distance)
      .def_readwrite("max_speed", &rac::ShieldConfig::max_speed)
      .def_readwrite("min_speed", &rac::ShieldConfig::min_speed)
      .def_readwrite("blind_speed", &rac::ShieldConfig::blind_speed)
      .def_readwrite("perception_timeout", &rac::ShieldConfig::perception_timeout)
      .def_readwrite("joint_limit_margin", &rac::ShieldConfig::joint_limit_margin)
      .def_readwrite("min_z", &rac::ShieldConfig::min_z)
      .def_readwrite("max_radius", &rac::ShieldConfig::max_radius)
      .def_readwrite("max_joint_speed", &rac::ShieldConfig::max_joint_speed)
      .def_readwrite("sweep_checks", &rac::ShieldConfig::sweep_checks)
      .def_readwrite("person_radius", &rac::ShieldConfig::person_radius)
      .def_readwrite("person_speed", &rac::ShieldConfig::person_speed);

  py::class_<rac::ShieldDecision>(m, "ShieldDecision")
      .def_property_readonly("q", [](const rac::ShieldDecision& d) { return Eigen::VectorXd(d.q); })
      .def_readonly("intervened", &rac::ShieldDecision::intervened)
      .def_property_readonly("reasons",
                             [](const rac::ShieldDecision& d) {
                               std::vector<std::string> out;
                               for (int i = 0; i < rac::reason::kCount; ++i) {
                                 if (d.reasons & (1u << i)) out.emplace_back(rac::reason::name(1u << i));
                               }
                               return out;
                             })
      .def_readonly("min_distance", &rac::ShieldDecision::min_distance)
      .def_readonly("speed_limit", &rac::ShieldDecision::speed_limit);

  py::class_<rac::SafetyShield>(m, "SafetyShield")
      .def(py::init<rac::ArmModel, const rac::ShieldConfig&>(), "model"_a, "config"_a)
      .def(
          "filter",
          [](const rac::SafetyShield& self, const Eigen::Ref<const Eigen::VectorXd>& q_current,
             const Eigen::Ref<const Eigen::VectorXd>& q_proposed, double dt,
             std::optional<Eigen::MatrixXd> human_points, double human_timestamp, double now) {
            const rac::JointVector qc = to_joints(self.model(), q_current);
            const rac::JointVector qp = to_joints(self.model(), q_proposed);
            const rac::HumanObservation human = make_human(human_points, human_timestamp);
            return self.filter(qc, qp, dt, human_points ? &human : nullptr, now);
          },
          "q_current"_a, "q_proposed"_a, "dt"_a, "human_points"_a, "human_timestamp"_a, "now"_a)
      .def("arm_points",
           [](const rac::SafetyShield& self, const Eigen::Ref<const Eigen::VectorXd>& q) {
             return Eigen::MatrixXd(self.arm_points(to_joints(self.model(), q)));
           })
      .def("speed_limit_at", &rac::SafetyShield::speed_limit_at, "distance"_a)
      .def_property("held_length", &rac::SafetyShield::held_length, &rac::SafetyShield::set_held_length);

  // ---- the whole control tick

  py::class_<rac::BeginResult>(m, "BeginResult")
      .def_readonly("task_should_propose", &rac::BeginResult::task_should_propose)
      .def_readonly("before", &rac::BeginResult::before)
      .def_readonly("after", &rac::BeginResult::after)
      .def_readonly("report", &rac::BeginResult::report)
      .def_readonly("fault_mask", &rac::BeginResult::fault_mask)
      .def_property_readonly("refused", [](const rac::BeginResult& r) {
        std::vector<std::pair<rac::RobotEvent, rac::RobotState>> out;
        for (int i = 0; i < r.refused_count; ++i) {
          const auto& x = r.refused[static_cast<std::size_t>(i)];
          out.emplace_back(x.event, x.state);
        }
        return out;
      });

  py::class_<rac::CoreOutput>(m, "CoreOutput")
      .def_property_readonly("q_command", [](const rac::CoreOutput& o) { return Eigen::VectorXd(o.q_command); })
      .def_readonly("torque", &rac::CoreOutput::torque)
      .def_readonly("state", &rac::CoreOutput::state)
      .def_property_readonly("shield", [](const rac::CoreOutput& o) -> py::object {
        return o.shield_ran ? py::cast(o.shield) : py::none();
      });

  py::class_<rac::ControlCore>(m, "ControlCore")
      .def(py::init([](const rac::ArmModel& model, double dt, const VecRef& vmax, const VecRef& amax,
                       const VecRef& jmax, const rac::FaultLimits& faults, const rac::ShieldConfig& shield,
                       double tracking_delay) {
             rac::CoreConfig c;
             c.dt = dt;
             c.tracking_delay = tracking_delay;
             c.max_velocity = to_vector(vmax, model.dof(), "max_velocity");
             c.max_acceleration = to_vector(amax, model.dof(), "max_acceleration");
             c.max_jerk = to_vector(jmax, model.dof(), "max_jerk");
             c.faults = faults;
             c.shield = shield;
             return std::make_unique<rac::ControlCore>(model, c);
           }),
           "model"_a, "dt"_a, "max_velocity"_a, "max_acceleration"_a, "max_jerk"_a, "faults"_a, "shield"_a,
           "tracking_delay"_a = 0.0)
      .def("request", &rac::ControlCore::request, "event"_a)
      .def(
          "begin",
          [](rac::ControlCore& self, double now, double stamp, const VecRef& position, const VecRef& velocity,
             const VecRef& load, const VecRef& temperature_c, const VecRef& voltage_v, const VecRef& current_a,
             const std::vector<int>& status, const std::vector<bool>& valid, std::uint32_t extra_faults,
             bool torque_on, bool estop) {
            const rac::Measurement m =
                make_measurement(stamp, position, velocity, load, temperature_c, voltage_v, current_a, status, valid);
            return self.begin(now, m, extra_faults, torque_on, estop);
          },
          "now"_a, "stamp"_a, "position"_a, "velocity"_a, "load"_a, "temperature_c"_a, "voltage_v"_a, "current_a"_a,
          "status"_a, "valid"_a, "extra_faults"_a, "torque_on"_a, "estop"_a)
      .def(
          "finish",
          [](rac::ControlCore& self, std::optional<Eigen::VectorXd> q_target,
             std::optional<Eigen::MatrixXd> human_points, double human_timestamp, double now, double held_length) {
            rac::JointVector target;
            if (q_target) target = to_vector(*q_target, self.config().max_velocity.size(), "q_target");
            const rac::HumanObservation human = make_human(human_points, human_timestamp);
            return self.finish(q_target ? &target : nullptr, human_points ? &human : nullptr, now, held_length);
          },
          "q_target"_a, "human_points"_a, "human_timestamp"_a, "now"_a, "held_length"_a)
      .def_property_readonly("state", &rac::ControlCore::state)
      .def_property_readonly("state_machine", &rac::ControlCore::state_machine, py::return_value_policy::reference_internal)
      .def_property_readonly("shield", &rac::ControlCore::shield, py::return_value_policy::reference_internal)
      .def_property_readonly("reference", [](const rac::ControlCore& c) -> py::object {
        return c.has_reference() ? py::cast(Eigen::VectorXd(c.reference())) : py::none();
      })
      .def_property_readonly("limiter_velocity",
                             [](const rac::ControlCore& c) { return Eigen::VectorXd(c.limiter().velocity()); });

  // ---- Stage 6: the fixed-rate C++ loop (no Python inside it)

  py::class_<rac::OfferTask>(m, "OfferTask")
      .def(py::init<double, double, int, std::optional<rac::ArmModel>>(), "perception_timeout"_a,
           "standoff"_a = 0.12, "ik_iterations"_a = 30, "ik_model"_a = py::none());

  py::class_<rac::Esp32Hardware>(m, "Esp32Hardware")
      .def(py::init([](const std::string& port, int baud, const std::vector<int>& zero_raw,
                       const std::vector<int>& direction, double connect_timeout, bool gripper) {
             if (zero_raw.size() != direction.size()) throw py::value_error("zero_raw and direction differ in length");
             std::vector<rac::ServoCalibration> cal;
             for (std::size_t i = 0; i < zero_raw.size(); ++i) cal.push_back({zero_raw[i], direction[i]});
             py::gil_scoped_release release;
             return std::make_unique<rac::Esp32Hardware>(port, baud, std::move(cal), connect_timeout, gripper);
           }),
           "port"_a, "baud"_a, "zero_raw"_a, "direction"_a, "connect_timeout"_a = 4.0, "gripper"_a = true)
      .def("info", [](const rac::Esp32Hardware& h) {
        const racp::InfoMsg& i = h.info();
        py::dict d;
        d["protocol_version"] = i.protocol_version;
        d["firmware"] = std::to_string(i.firmware_major) + "." + std::to_string(i.firmware_minor);
        d["calibrated"] = bool(i.calibrated);
        d["config_hash"] = i.config_hash;
        d["ids"] = std::vector<int>(i.ids, i.ids + i.count);
        return d;
      });

  py::class_<rac::TimingStats>(m, "TimingStats")
      .def_readonly("ticks", &rac::TimingStats::ticks)
      .def_readonly("late_ticks", &rac::TimingStats::late_ticks)
      .def_readonly("overruns", &rac::TimingStats::overruns)
      .def_readonly("lateness_p50", &rac::TimingStats::lateness_p50)
      .def_readonly("lateness_p99", &rac::TimingStats::lateness_p99)
      .def_readonly("lateness_max", &rac::TimingStats::lateness_max)
      .def_readonly("compute_p50", &rac::TimingStats::compute_p50)
      .def_readonly("compute_p99", &rac::TimingStats::compute_p99)
      .def_readonly("compute_max", &rac::TimingStats::compute_max);

  py::class_<rac::RuntimeSnapshot>(m, "RuntimeSnapshot")
      .def_property_readonly("q_command", [](const rac::RuntimeSnapshot& s) { return Eigen::VectorXd(s.q_command); })
      .def_readonly("state", &rac::RuntimeSnapshot::state)
      .def_readonly("faults", &rac::RuntimeSnapshot::faults)
      .def_readonly("torque", &rac::RuntimeSnapshot::torque)
      .def_readonly("now", &rac::RuntimeSnapshot::now);

  py::class_<rac::Runtime>(m, "Runtime")
      .def(py::init([](const rac::ArmModel& model, double dt, const VecRef& vmax, const VecRef& amax,
                       const VecRef& jmax, const rac::FaultLimits& faults, const rac::ShieldConfig& shield,
                       double tracking_delay, rac::Esp32Hardware& hardware, rac::OfferTask& task) {
             rac::CoreConfig c;
             c.dt = dt;
             c.tracking_delay = tracking_delay;
             c.max_velocity = to_vector(vmax, model.dof(), "max_velocity");
             c.max_acceleration = to_vector(amax, model.dof(), "max_acceleration");
             c.max_jerk = to_vector(jmax, model.dof(), "max_jerk");
             c.faults = faults;
             c.shield = shield;
             return std::make_unique<rac::Runtime>(model, c, hardware, task, dt);
           }),
           "model"_a, "dt"_a, "max_velocity"_a, "max_acceleration"_a, "max_jerk"_a, "faults"_a, "shield"_a,
           "tracking_delay"_a, "hardware"_a, "task"_a,
           py::keep_alive<1, 10>(), py::keep_alive<1, 11>())  // the loop uses the hardware and the task
      .def("start", &rac::Runtime::start)
      .def("stop", &rac::Runtime::stop, py::call_guard<py::gil_scoped_release>())
      .def_property_readonly("running", &rac::Runtime::running)
      .def("request", &rac::Runtime::request, "event"_a)
      .def("set_human",
           [](rac::Runtime& self, const Eigen::MatrixXd& points, double timestamp) {
             self.set_human(make_human(points, timestamp).points, timestamp);
           },
           "points"_a, "timestamp"_a)
      .def("clear_human", &rac::Runtime::clear_human)
      .def("snapshot", &rac::Runtime::snapshot)
      .def("stats", &rac::Runtime::stats)
      .def_static("now", &rac::Runtime::now);

  // ---- Stage 5: laptop <-> board link, and a fake board for running it without hardware

  py::module_ b = m.def_submodule("board", "Board protocol constants (protocol/src/rac_protocol.h)");
  b.attr("PROTOCOL_VERSION") = racp::kVersion;
  b.attr("DISABLED") = static_cast<int>(racp::BoardState::kDisabled);
  b.attr("FOLLOWING") = static_cast<int>(racp::BoardState::kFollowing);
  b.attr("HOLDING") = static_cast<int>(racp::BoardState::kHolding);
  b.attr("WATCHDOG") = racp::board_fault::kWatchdog;
  b.attr("SOFT_STOP") = racp::board_fault::kSoftStop;
  b.attr("SERVO_MISSING") = racp::board_fault::kServoMissing;
  b.attr("UNDER_VOLTAGE") = racp::board_fault::kUnderVoltage;
  b.attr("OVER_TEMPERATURE") = racp::board_fault::kOverTemperature;
  b.attr("CLAMPED") = racp::board_fault::kClamped;
  b.attr("UNCALIBRATED") = racp::board_fault::kUncalibrated;

  py::class_<rac::BoardLink>(m, "BoardLink")
      .def(py::init<const std::string&, int>(), "port"_a, "baud"_a)
      .def("hello", &rac::BoardLink::hello)
      .def("enable", &rac::BoardLink::enable)
      .def("disable", &rac::BoardLink::disable)
      .def("clear_fault", &rac::BoardLink::clear_fault)
      .def("set_middle", &rac::BoardLink::set_middle, "servo"_a)
      .def("send_positions", &rac::BoardLink::send_positions, "goals"_a)
      .def("poll", &rac::BoardLink::poll, "timeout_ms"_a, py::call_guard<py::gil_scoped_release>())
      .def("telemetry",
           [](const rac::BoardLink& link) -> py::object {
             if (!link.telemetry()) return py::none();
             const rac::BoardTelemetry& t = *link.telemetry();
             const racp::TelemetryMsg& msg = t.msg;
             py::list pos, speed, load, volt, temp, status, current, valid, torque;
             for (std::uint8_t i = 0; i < msg.count; ++i) {
               const racp::ServoTelemetry& s = msg.servo[i];
               pos.append(s.position);
               speed.append(s.speed);
               load.append(s.load);
               volt.append(s.voltage_dv);
               temp.append(s.temperature_c);
               status.append(s.status);
               current.append(s.current_raw);
               valid.append(bool(s.flags & racp::kServoValid));
               torque.append(bool(s.flags & racp::kServoTorque));
             }
             py::dict d;
             d["state"] = static_cast<int>(msg.state);
             d["board_faults"] = msg.board_faults;
             d["soft_stop"] = bool(msg.soft_stop);
             d["last_seq"] = msg.last_seq;
             d["loop_us_max"] = msg.loop_us_max;
             d["rx_errors"] = msg.rx_errors;
             d["seq"] = t.seq;
             d["board_stamp_us"] = t.board_stamp_us;
             d["received_at"] = t.received_at;
             d["position"] = pos;
             d["speed"] = speed;
             d["load"] = load;
             d["voltage_dv"] = volt;
             d["temperature_c"] = temp;
             d["status"] = status;
             d["current_raw"] = current;
             d["valid"] = valid;
             d["torque"] = torque;
             return std::move(d);
           })
      .def("info",
           [](const rac::BoardLink& link) -> py::object {
             if (!link.info()) return py::none();
             const racp::InfoMsg& i = *link.info();
             py::dict d;
             d["protocol_version"] = i.protocol_version;
             d["firmware"] = std::to_string(i.firmware_major) + "." + std::to_string(i.firmware_minor);
             d["calibrated"] = bool(i.calibrated);
             d["config_hash"] = i.config_hash;
             d["ids"] = std::vector<int>(i.ids, i.ids + i.count);
             return std::move(d);
           })
      .def("last_nack",
           [](const rac::BoardLink& link) -> py::object {
             if (!link.last_nack()) return py::none();
             py::dict d;
             d["rejected"] = static_cast<int>(link.last_nack()->rejected);
             d["reason"] = static_cast<int>(link.last_nack()->reason);
             d["seq"] = link.last_nack()->seq;
             return std::move(d);
           })
      .def("stats",
           [](const rac::BoardLink& link) {
             const auto s = link.stats();
             py::dict d;
             d["frames_ok"] = s.frames_ok;
             d["crc_errors"] = s.crc_errors;
             d["cobs_errors"] = s.cobs_errors;
             d["overflows"] = s.overflows;
             d["telemetry"] = s.telemetry;
             d["nacks"] = s.nacks;
             d["version_mismatch"] = s.version_mismatch;
             d["send_failures"] = s.send_failures;
             return d;
           })
      .def_static("now", &rac::BoardLink::now);

#if defined(RAC_HAVE_FAKE_BOARD)  // POSIX only (pseudo-terminal)
  py::class_<rac::FakeBoard>(m, "FakeBoard")
      .def(py::init([](const std::vector<int>& ids, const std::vector<int>& min_raw, const std::vector<int>& max_raw,
                       const std::vector<int>& speed_raw, bool calibrated, int watchdog_ms, int config_hash,
                       const std::vector<double>& start_raw) {
             const std::size_t n = ids.size();
             if (n == 0 || n > racp::kMaxServos || min_raw.size() != n || max_raw.size() != n || speed_raw.size() != n) {
               throw py::value_error("ids, min_raw, max_raw, speed_raw must have the same length (1..8)");
             }
             racp::BoardConfig c;
             c.count = static_cast<std::uint8_t>(n);
             for (std::size_t i = 0; i < n; ++i) {
               c.ids[i] = static_cast<std::uint8_t>(ids[i]);
               c.min_raw[i] = static_cast<std::uint16_t>(min_raw[i]);
               c.max_raw[i] = static_cast<std::uint16_t>(max_raw[i]);
               c.speed_raw[i] = static_cast<std::uint16_t>(speed_raw[i]);
             }
             c.calibrated = calibrated;
             c.watchdog_ms = static_cast<std::uint32_t>(watchdog_ms);
             c.config_hash = static_cast<std::uint16_t>(config_hash);
             return std::make_unique<rac::FakeBoard>(c, start_raw);
           }),
           "ids"_a, "min_raw"_a, "max_raw"_a, "speed_raw"_a, "calibrated"_a = true, "watchdog_ms"_a = 200,
           "config_hash"_a = 0, "start_raw"_a = std::vector<double>{})
      .def_property_readonly("port", &rac::FakeBoard::port)
      .def("set_soft_stop", &rac::FakeBoard::set_soft_stop, "on"_a)
      .def("set_voltage_dv", &rac::FakeBoard::set_voltage_dv, "dv"_a)
      .def("set_temperature", &rac::FakeBoard::set_temperature, "servo"_a, "celsius"_a)
      .def("set_missing", &rac::FakeBoard::set_missing, "servo"_a, "missing"_a)
      .def("set_blocked", &rac::FakeBoard::set_blocked, "servo"_a, "blocked"_a)
      .def("set_silent", &rac::FakeBoard::set_silent, "silent"_a)
      .def("move_by_hand", &rac::FakeBoard::move_by_hand, "servo"_a, "raw"_a)
      .def("positions", &rac::FakeBoard::positions)
      .def_property_readonly("state", [](const rac::FakeBoard& f) { return static_cast<int>(f.state()); })
      .def_property_readonly("faults", &rac::FakeBoard::faults);
#endif
}
