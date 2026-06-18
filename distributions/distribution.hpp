#pragma once

#include <vector>

class Distribution {
public:
    virtual std::vector<double> mom(const std::vector<double>& data) const = 0;
    virtual std::vector<double> mle(const std::vector<double>& data) const = 0;

    virtual double logLikelihood(const std::vector<double>& data, const std::vector<double>& theta) const = 0;
    virtual std::vector<double> score(const std::vector<double>& data, const std::vector<double>& theta) const = 0;
    virtual std::vector<std::vector<double>> hessian(const std::vector<double>& data, const std::vector<double>& theta) const = 0;

    virtual ~Distribution() = default;
};
