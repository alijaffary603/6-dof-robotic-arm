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

#include "rac/ik.hpp"
#include "rac/kinematics.hpp"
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
}
