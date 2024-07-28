// c++ to python link https://www.youtube.com/watch?v=_5T70cAXDJ0&pp=ygUaYysrIHRvIHB5dGhvbiB0aGUgZWFzeSB3YXk%3D

#include <cassert>
#include <vector>

#include <pybind11/pybind11.h>
namespace py = pybind11;

// Define point with addition and scalar multiplication
template <typename T>
class point {
public:
    T x;
    T y;
    point(T const& x_in, T const& y_in)
        : x(x_in)
        , y(y_in) {}
};   // namespace Python.htemplate<typenameT>class point
template <typename T>
auto operator+(point<T> const& LHS, point<T> const& RHS) -> point<T> {
    return point<T>(LHS.x + RHS.x, LHS.y + RHS.y);
}
template <typename T>
auto operator-(point<T> const& LHS, point<T> const& RHS) -> point<T> {
    return point<T>(LHS.x - RHS.x, LHS.y - RHS.y);
}
template <typename T>
auto operator*(double const LHS, point<T> const& RHS) -> point<T> {
    return point<T>(LHS * RHS.x, LHS * RHS.y);
}

// calculates and returns numPts + 1 points on the cubic bezier curve of the first four points in ctrlPts
// should only be called if there are at least 4 points left in ctrlPts
template <typename T>
auto CubicBezier(std::vector<point<T>> const& ctrlPts, std::vector<point<T>>& ret = std::vector<point<double>>(),
                 uint32_t const numPts = 100) -> std::vector<point<double>>& {
    // assert(ctrlPts.size() >= 4);
    ret.reserve(ret.size() + numPts);
    double const increment = 1.0 / numPts;
    // Formula: P(t) = P_0 + t (-3P_0 + 3P_1) + t^2 (3p_0 - 6P_1 + 3P_2) + t^3 (-P_0 + 3P_1 - 3P_2 + P_3)
    for (double t = 0; t <= 1; t += increment) {
        ret.push_back(ctrlPts[0] + (t * ((-3 * ctrlPts[0]) + (3 * ctrlPts[1])))
                      + ((pow(t, 2)) * ((3 * ctrlPts[0]) - (6 * ctrlPts[1]) + (3 * ctrlPts[2])))
                      + ((pow(t, 3)) * ((-1 * ctrlPts[0]) + (3 * ctrlPts[1]) - (3 * ctrlPts[2]) + ctrlPts[3])));
    }
    return ret;
}

// calculates and returns numPts + 1 points on the cubic bezier curve of the first four points in ctrlPts
// should only be called if there are at least 3 points left in ctrlPts
template <typename T>
auto QuadraticBezier(std::vector<point<T>> const& ctrlPts, std::vector<point<T>>& ret = std::vector<point<double>>(),
                     uint32_t const numPts = 100) -> std::vector<point<double>>& {
    // assert(ctrlPts.size() >= 3);
    ret.reserve(ret.size() + numPts);
    double const increment = 1.0 / numPts;
    // Formula: P(t) = P_0 * (1-t)^2 + 2(1-t)t * P_1 + t^2 * P_2
    for (double t = 0; t <= 1; t += increment) {
        ret.push_back((pow(1 - t, 2) * ctrlPts[0]) + (2 * (1 - t) * t * ctrlPts[1]) + (pow(t, 2) * ctrlPts[2]));
    }
    return ret;
}


// takes in set of points and points per bezier curve and returns at most ceil(|points|/3) * (ppBC-1) + 1  points
template <typename T>
auto BezierSpline(std::vector<point<T>> const& points, uint32_t const ppBC = 100) -> std::vector<point<double>> {
    uint32_t beginRange = 0;
    std::vector<point<double>> ret;
    ret.reserve((1 + (ppBC * (1 + (points.size() / 3)))));
    // Go until you are within the last five elements of the list
    for (; beginRange + 3 < points.size() - 6; beginRange += 3) {
        ret.pop_back();
        CubicBezier(std::vector<point<T>>(points.begin() + beginRange, points.begin() + beginRange + 3), ret, ppBC);
    }
    // can be computed using only cubics
    // either 1 or 4 points left
    if (points.size() % 3 == 1) {
        if (points.size() == 1) {
            ret.emplace_back(static_cast<double>(points[0].x), static_cast<double>(points[0].y));
            return ret;
        }
        ret.pop_back();
        CubicBezier(std::vector<point<T>>(points.begin() + beginRange, points.begin() + beginRange + 3), ret, ppBC);
        // can be computed using cubics then last two are quadratic
        // either 2 or 5 points left
    } else if (points.size() % 3 == 2) {
        if (beginRange + 2 < points.size()) {
            ret.pop_back();
            QuadraticBezier(std::vector<point<T>>(points.begin() + beginRange, points.begin() + beginRange + 3), ret,
                            ppBC);
            beginRange += 2;
        }
        ret.pop_back();
        QuadraticBezier(std::vector<point<T>>(points.begin() + beginRange, points.begin() + beginRange + 3), ret, ppBC);
        // Can be computed using cubics then last one is quadratic
    } else {
        ret.pop_back();
        QuadraticBezier(std::vector<point<T>>(points.begin() + beginRange, points.begin() + beginRange + 3), ret, ppBC);
    }
    return ret;
}

PYBIND11_MODULE(calculate_splines, handle) {
    handle.doc() = "c++ program to calculate Bezier splines";
    // name in python of module
    handle.def("CalculateSpline", &BezierSpline<double>);
}