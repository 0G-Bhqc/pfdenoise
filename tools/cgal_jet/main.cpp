#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/jet_smooth_point_set.h>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Kernel = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point = Kernel::Point_3;

int main(int argc, char** argv) {
  try {
    if (argc != 4) {
      throw std::runtime_error("usage: pfdenoise_cgal_jet INPUT.xyz OUTPUT.xyz K");
    }
    std::size_t parsed = 0;
    const unsigned long k = std::stoul(argv[3], &parsed);
    if (parsed != std::string(argv[3]).size() || k < 6 || k > 1000000) {
      throw std::runtime_error("K must be an integer between 6 and 1000000");
    }
    std::ifstream input(argv[1]);
    if (!input) {
      throw std::runtime_error("cannot open input");
    }
    std::vector<Point> points;
    double x, y, z;
    while (input >> x) {
      if (!(input >> y >> z) || !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        throw std::runtime_error("input must contain finite XYZ triples");
      }
      points.emplace_back(x, y, z);
    }
    if (!input.eof() || points.size() <= k) {
      throw std::runtime_error("input is malformed or has too few points");
    }
    CGAL::jet_smooth_point_set<CGAL::Sequential_tag>(
        points, static_cast<unsigned int>(k),
        CGAL::parameters::degree_fitting(2).degree_monge(2));
    std::ofstream output(argv[2]);
    if (!output) {
      throw std::runtime_error("cannot open output");
    }
    output << std::setprecision(17);
    for (const auto& point : points) {
      if (!std::isfinite(point.x()) || !std::isfinite(point.y()) || !std::isfinite(point.z())) {
        throw std::runtime_error("CGAL returned nonfinite coordinates");
      }
      output << point.x() << ' ' << point.y() << ' ' << point.z() << '\n';
    }
    if (!output) {
      throw std::runtime_error("cannot write output");
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
