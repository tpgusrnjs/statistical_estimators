#pragma once

#include "distribution.hpp"

#include <cmath>
#include <numeric>
#include <vector>

class Binomial : public Distribution {
public:
    explicit Binomial(int trials) : trials(trials) {}

    std::vector<double> mom(const std::vector<double>& data) const override {
        return mle(data);
    }

    std::vector<double> mle(const std::vector<double>& data) const override {
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        return {sum / (trials * data.size())};
    }

    double logLikelihood(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double p = theta[0];
        double loglik = 0.0;

        for (double x : data) {
            loglik += logChoose(trials, x) + x * std::log(p) + (trials - x) * std::log(1.0 - p);
        }

        return loglik;
    }

    std::vector<double> score(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double p = theta[0];
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        double total = trials * data.size();
        return {sum / p - (total - sum) / (1.0 - p)};
    }

    std::vector<std::vector<double>> hessian(const std::vector<double>& data, const std::vector<double>& theta) const override {
        double p = theta[0];
        double sum = std::accumulate(data.begin(), data.end(), 0.0);
        double total = trials * data.size();
        return {{-sum / (p * p) - (total - sum) / ((1.0 - p) * (1.0 - p))}};
    }

private:
    int trials;

    double logChoose(int n, double k) const {
        return std::lgamma(n + 1.0) - std::lgamma(k + 1.0) - std::lgamma(n - k + 1.0);
    }
};
