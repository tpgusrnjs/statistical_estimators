#pragma once

#include "distribution.hpp"

#include <cmath>
#include <numeric>
#include <vector>

class Poisson : public Distribution {
public:
    std::vector<double> mom(const std::vector<double>& data) const override {
        return mle(data);
    }

    std::vector<double> mle(const std::vector<double>& data) const override {
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        return {sum / data.size()};
    }

    double logLikelihood(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double lambda = theta[0];
        double loglik = 0.0;

        for (double x : data) {
            loglik += x * std::log(lambda) - lambda - std::lgamma(x + 1.0);
        }

        return loglik;
    }

    std::vector<double> score(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double lambda = theta[0];
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        return {sum / lambda - data.size()};
    }

    std::vector<std::vector<double>> hessian(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double lambda = theta[0];
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        return {{-sum / (lambda * lambda)}};
    }
};
