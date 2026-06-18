#pragma once

#include <cmath>
#include <functional>

struct NewtonResult {
    double theta;
    int iterations;
};

class NewtonRaphson {
public:
    NewtonResult maximize(
        double initialTheta,
        const std::function<double(double)>& gradient,
        const std::function<double(double)>& hessian,
        int maxIterations = 100,
        double tolerance = 1e-10
    ) const {
        double theta = initialTheta;

        for (int iteration = 1; iteration <= maxIterations; ++iteration) {
            double next = theta - gradient(theta) / hessian(theta);

            if (std::abs(next - theta) < tolerance) {
                return {next, iteration};
            }

            theta = next;
        }

        return {theta, maxIterations};
    }
};
