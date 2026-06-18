#pragma once

#include <cmath>
#include <functional>

struct GDResult {
    double theta;
    int iterations;
};

class GradientDescent {
public:
    GDResult maximize(
        double theta,
        const std::function<double(double)>& gradient,
        double learningRate = 0.01,
        int maxIterations = 10000,
        double tolerance = 1e-8
    ) const {
        for (int i = 1; i <= maxIterations; ++i) {
            double next = theta + learningRate * gradient(theta);

            if (std::abs(next - theta) < tolerance) {
                return {next, i};
            }

            theta = next;
        }

        return {theta, maxIterations};
    }
};
