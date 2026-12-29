#include <cmath>
#include <cstdio>
#include <vector>

#include "rootba_abi.h"

static int failures = 0;

static void expect(bool condition, const char* name) {
  if (!condition) std::printf("failure %d: %s\n", ++failures, name);
}

int main() {
  constexpr int C = 4, P = 21;
  std::vector<float> cameras, points, pixels, y(9 * C);
  std::vector<int32_t> view, owner;
  for (int i = 0; i <= 3 * P + 2; ++i) points.push_back(std::sin(float(i * i)));
  for (int c = 0; c < C; ++c) {
    const float shift = 0.5f * float(c);
    cameras.insert(cameras.end(), {0.02f * shift, 0.1f * shift, 0.0f, -shift, 0.1f, -5.0f, 500.0f, -0.05f, 0.01f});
    for (int p = 0; p < P; ++p) {
      const float *x = &points[3 * p], focal = 500.0f / (5.0f - x[2]);
      view.push_back(c), owner.push_back(p);
      pixels.insert(pixels.end(), {focal * (x[0] - shift) + float(p % 2), focal * x[1]});
    }
  }
  const rba_problem problem{sizeof(problem), C, P + 1, C * P, &cameras[0], &points[0], &pixels[0], &view[0], &owner[0]};
  rba_settings settings{sizeof(settings), RBA_LOSS_HUBER, 0, 3, 8, 10, 50, 1.0f, 1e-3f, 0.2f, 4.0f, 1e-3f, 0.5f};
  float pair[2], before[2];
  const std::vector<float> ones(1500, 1.0f);
  expect(rba_dot2(&ones[0], &ones[0], 1500, pair) == RBA_OK && pair[0] == 1500.0f, "dot2");
  expect(rba_evaluate(&problem, &settings, before) == RBA_OK, "evaluate");
  expect(rba_apply_operator(&problem, &settings, &cameras[0], &y[0], pair) == RBA_OK, "operator");

  std::vector<float> projected(3 * P), state(cameras), moved(points);
  expect(rba_marginalize_landmark(&points[0], &points[0], &projected[0], P, 3, 8) == RBA_OK, "marginalize");
  for (float value : projected) expect(std::fabs(value) < 1e-5f, "nullspace");

  rba_result result{sizeof(result), 0, 0, 0, 0, 0.0f, &state[0], &moved[0]};
  for (int32_t kind : {RBA_BLOCK_JACOBI, RBA_POWER_SERIES}) {
    settings.preconditioner = kind;
    expect(rba_solve(&problem, &settings, &result) == RBA_OK && result.objective < 0.5f * before[0], "solve");
    expect(moved.back() == points.back(), "point without observations");
  }
  owner[7] = P + 1;
  expect(rba_solve(&problem, &settings, &result) == RBA_INDEX_OUT_OF_RANGE, "index range");
  std::printf("%d failures\n", failures);
  return failures != 0;
}
