
// define point with addition and scalar multiplication
#include <xutility>
template <typename T> class point {
public:
  T x;
  T y;
  point(T const &x_in, T const &y_in) : x(x_in), y(y_in) {}
};

template <typename T> auto operator+(point<T> LHS, point<T> RHS) -> point<T> {
  return point<T>(LHS.x + RHS.x, LHS.y + RHS.y);
}
