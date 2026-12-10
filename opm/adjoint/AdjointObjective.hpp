/*
  Copyright 2026 SINTEF Digital, Mathematics and Cybernetics.

  This file is part of the Open Porous Media project (OPM).

  OPM is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  OPM is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with OPM.  If not, see <http://www.gnu.org/licenses/>.
*/
/*!
 * \file
 * \brief Objective functions for the adjoint solver.
 *
 * Per-substep sum objectives J = sum_k J_k(x_k, xw_k), selected with
 * --adjoint-objective:
 *
 *  - "pressure-average": J = (1/N) sum_i x_i[pressureIdx] at the final
 *    substep (reservoir-state validation objective).
 *  - "bhp:<WELL>": J = sum_k dt_k BHP(x_k) (well primary variable;
 *    exact dJ/dx_w, exercises the well coupling without approximation).
 *  - Rate-family objectives, all represented as a sum of rate terms
 *    (single- or multi-term):
 *      "rate:<WELL>:<phase>"                J += dt q
 *      "match:<WELL>:<phase>:<target>"      J += dt (q - q_t)^2
 *      "matchref:<WELL>:<phase>:<refcase>"  J += dt (q - q_obs(t))^2
 *      "matchsum:<refcase>:<W>.<p>[*<w>][+<W>.<p>[*<w>]]..."
 *                                           J += sum_terms w dt (q - q_obs)^2
 *    Observed curves are read from the reference run's summary via
 *    ESmry, interpolated linearly in time and converted from the file's
 *    rate unit to the internal SI/sign convention.
 *  - "matchfip:<phase>:<refcase>": fluid in place per FIPNUM region,
 *    J = sum_k dt sum_r (V_r(x_k) - V_r,obs(t))^2, where V_r is the
 *    surface volume of the phase's component in region r (free and
 *    dissolved, as R?IP reports it) and V_r,obs the reference run's R?IP:r.
 *    <phase> may also be gasfree (gas in the gas phase, RGIPG) or
 *    gasdissolved (gas in the liquid, RGIPL), and several parts may be
 *    summed with weights: "gasfree+gasdissolved*4" adds
 *    4 sum_k dt sum_r (RGIPL_r - RGIPL_r,obs)^2 to the free-gas misfit.
 *    Takes :w=, :t0=, :t1= like the rate family; the window defaults to the
 *    reference summary's span. In place scales with pore volume, so this
 *    objective also has an explicit PV-multiplier derivative
 *    (addStepPvGradient).
 *
 * Rate-family extensions:
 *  - Well names may be shell patterns ('*', '?'), expanded against the
 *    schedule at construction; one spec term fans out into one RateTerm
 *    per matching well.
 *  - Optional trailing suffix tokens apply to every term of the spec:
 *      :w=<weight>   per-term weight (multiplies matchsum per-term *<w>)
 *      :t0=<days>    window start (substep contributes iff its end time
 *      :t1=<days>    lies inside [t0, t1])
 *    e.g. "matchref:OP*:oil:REFCASE:w=2:t0=0:t1=365".
 *  - A matchref/matchsum term without an explicit window defaults to the
 *    reference summary's time span, so times outside the observed data
 *    contribute nothing (instead of a flat-extrapolated misfit).
 *  - Per-substep term values are accumulated (termObjectiveValues());
 *    the per-term breakdown of J is part of the gradient output.
 *
 * Phase is one of oil|water|gas.
 */
#ifndef OPM_ADJOINT_OBJECTIVE_HPP
#define OPM_ADJOINT_OBJECTIVE_HPP

#include <opm/common/ErrorMacros.hpp>
#include <opm/common/OpmLog/OpmLog.hpp>

#include <opm/io/eclipse/ESmry.hpp>

#include <opm/input/eclipse/Schedule/Schedule.hpp>

#include <fmt/format.h>

#include <opm/models/utils/propertysystem.hh>

#include <opm/adjoint/AdjointParallel.hpp>

#include <dune/common/fvector.hh>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <opm/adjoint/AdjointObjectiveSpec.hpp>

namespace Opm {

template<class TypeTag>
class AdjointObjectiveFunction
{
public:
    using Simulator = GetPropType<TypeTag, Properties::Simulator>;
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using Indices = GetPropType<TypeTag, Properties::Indices>;
    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;
    using Evaluation = GetPropType<TypeTag, Properties::Evaluation>;
    using IntensiveQuantities = GetPropType<TypeTag, Properties::IntensiveQuantities>;
    using LocalResidual = GetPropType<TypeTag, Properties::LocalResidual>;
    static constexpr int numEq = getPropValue<TypeTag, Properties::NumEq>();

    using Kind = Adjoint::ObjectiveKind;
    using TermType = Adjoint::ObjectiveTermType;
    using ObjectiveSpec = Adjoint::ObjectiveSpec;

    //! One rate term of the objective (one concrete well).
    struct RateTerm
    {
        std::string well;
        unsigned canonicalPhaseIdx{0};
        unsigned canonicalCompIdx{0};
        TermType type{TermType::Rate};
        Scalar weight{1.0};
        Scalar targetRate{0.0};        //!< MatchConst (internal units)
        std::string referenceCase{};   //!< MatchRef
        std::string label{};           //!< "<type>:<well>:<phase>" for output
        //! Substep contributes iff its end time [days] is in the window.
        //! For MatchRef without an explicit window this defaults to the
        //! reference summary's time span (set at load).
        mutable Scalar windowStartDays{-std::numeric_limits<Scalar>::max()};
        mutable Scalar windowEndDays{std::numeric_limits<Scalar>::max()};
        bool windowExplicit{false};
        // observed curve (lazily loaded)
        mutable bool loaded{false};
        mutable bool clampWarned{false};        //!< out-of-window warning shown
        mutable std::vector<Scalar> obsTimes;   //!< days
        mutable std::vector<Scalar> obsValues;  //!< internal units/sign
    };

    AdjointObjectiveFunction(const std::string& spec, const Schedule& schedule)
        : AdjointObjectiveFunction(ObjectiveSpec::parse(spec), schedule)
    {}

    AdjointObjectiveFunction(const ObjectiveSpec& spec, const Schedule& schedule)
    {
        kind_ = spec.kind;
        if (kind_ == Kind::WellBhp) {
            wellName_ = spec.wellName;
            bhpWindowStartDays_ = spec.windowStartDays;
            bhpWindowEndDays_ = spec.windowEndDays;
            if (!schedule.hasWell(wellName_)) {
                OPM_THROW(std::runtime_error,
                          "Adjoint objective bhp: unknown well '" +
                          wellName_ + "'");
            }
        }
        if (kind_ == Kind::FipMatchRef) {
            fip_.parts = fipParts_(spec.phase);
            fip_.referenceCase = spec.referenceCase;
            fip_.weight = spec.weight;
            fip_.windowStartDays = spec.windowStartDays;
            fip_.windowEndDays = spec.windowEndDays;
            fip_.windowExplicit = spec.windowExplicit;
        }
        for (const auto& ts : spec.terms) {
            for (const auto& wellName : expandWells_(ts.wells, schedule)) {
                RateTerm term;
                term.well = wellName;
                setPhase_(term, ts.phase);
                term.type = ts.type;
                term.weight = ts.weight;
                term.targetRate = ts.targetRateSi;
                term.referenceCase = ts.referenceCase;
                term.windowStartDays = ts.windowStartDays;
                term.windowEndDays = ts.windowEndDays;
                term.windowExplicit = ts.windowExplicit;
                term.label = termLabel_(term, ts.phase);
                terms_.push_back(std::move(term));
            }
        }
        termValues_.assign(terms_.size(), 0.0);
    }

    Kind kind() const
    { return kind_; }

    const std::string& wellName() const
    { return wellName_; }

    const std::vector<RateTerm>& rateTerms() const
    { return terms_; }

    //! \brief Zero the per-term value accumulators (call before a sweep).
    void resetTermValues() const
    { std::fill(termValues_.begin(), termValues_.end(), 0.0); }

    //! \brief Per-term accumulated objective values (local; reduce like J).
    //!        Indexed like rateTerms(); empty for non-rate objectives.
    const std::vector<Scalar>& termObjectiveValues() const
    { return termValues_; }

    //! \brief True if the objective has well terms involving \p well.
    bool involvesWell(const std::string& well) const
    {
        if (kind_ == Kind::WellBhp) {
            return well == wellName_;
        }
        return std::any_of(terms_.begin(), terms_.end(),
                           [&well](const auto& t) { return t.well == well; });
    }

    //! \brief Value contribution of substep \p k; the simulator must hold
    //!        the (recorded) state of substep k.
    Scalar stepValue(const Simulator& simulator, int k, int numSubsteps,
                     double dt) const
    {
        switch (kind_) {
        case Kind::PressureAverage: {
            if (k != numSubsteps - 1) {
                return 0.0;
            }
            const auto& solution = simulator.model().solution(/*timeIdx=*/0);
            Scalar sum = 0.0;
            for (std::size_t i = 0; i < solution.size(); ++i) {
                if (par_ && !par_->interior(i)) {
                    continue;  // skip ghost cells (owned by another rank)
                }
                sum += solution[i][Indices::pressureSwitchIdx];
            }
            if (par_) {
                return par_->sum(sum) / globalNumCells_(simulator);
            }
            return sum / solution.size();
        }
        case Kind::WellBhp: {
            // No BHP, and no gradient, before the schedule defines the well.
            if (!bhpInWindow_(simulator.time() + dt) ||
                !wellDefined_(simulator, wellName_)) {
                return 0.0;
            }
            const auto& wellState =
                simulator.problem().wellModel().wellState();
            return dt * wellState.well(wellName_).bhp;
        }
        case Kind::RateTerms: {
            const auto& wellState =
                simulator.problem().wellModel().wellState();
            Scalar sum = 0.0;
            for (std::size_t ti = 0; ti < terms_.size(); ++ti) {
                const auto& term = terms_[ti];
                // A well that the schedule has not defined yet at this
                // substep is absent from the well state. Its rate is zero,
                // as in the summary, and independent of the state, so the
                // term has its q = 0 value here and no gradient.
                if (!wellDefined_(simulator, term.well)) {
                    const Scalar v = termValue_(simulator, term, dt, 0.0);
                    termValues_[ti] += v;
                    sum += v;
                    continue;
                }
                const int phasePos =
                    FluidSystem::canonicalToActivePhaseIdx(term.canonicalPhaseIdx);
                const Scalar q =
                    wellState.well(term.well).surface_rates[phasePos];
                const Scalar v = termValue_(simulator, term, dt, q);
                termValues_[ti] += v;
                sum += v;
            }
            return sum;
        }
        case Kind::FipMatchRef:
            return fipStep_(simulator, k, dt).value;
        }
        return 0.0;
    }

    //! \brief Add dJ_k/dx_r to \p gradient (reservoir part).
    template<class GradientVector>
    void addStepGradient(const Simulator& simulator,
                         int k,
                         int numSubsteps,
                         double dt,
                         GradientVector& gradient) const
    {
        if (kind_ == Kind::FipMatchRef) {
            const auto& step = fipStep_(simulator, k, dt);
            for (std::size_t p = 0; p < step.inPlace.size(); ++p) {
                for (std::size_t i = 0; i < step.inPlace[p].size(); ++i) {
                    const Scalar f = step.factor[p][fip_.region[i]];
                    for (int pvIdx = 0; pvIdx < numEq; ++pvIdx) {
                        gradient[i][pvIdx] += f * step.inPlace[p][i].derivative(pvIdx);
                    }
                }
            }
            return;
        }
        if (kind_ != Kind::PressureAverage || k != numSubsteps - 1) {
            return;
        }
        const std::size_t numCells = simulator.model().solution(0).size();
        const Scalar denom = par_ ? globalNumCells_(simulator)
                                  : static_cast<Scalar>(numCells);
        for (std::size_t i = 0; i < numCells; ++i) {
            // ghost cells get the same per-cell weight; their rhs rows are
            // zeroed before the transposed solve, so this is harmless and
            // keeps the interior rows correct.
            gradient[i][Indices::pressureSwitchIdx] += 1.0 / denom;
        }
    }

    //! \brief Add the explicit dJ_k/d(pvmult_i) to \p gradientPv: in place
    //!        is proportional to pore volume. Zero for the other objectives.
    void addStepPvGradient(const Simulator& simulator, int k, double dt,
                           std::vector<Scalar>& gradientPv) const
    {
        if (kind_ != Kind::FipMatchRef) {
            return;
        }
        const auto& step = fipStep_(simulator, k, dt);
        for (std::size_t p = 0; p < step.inPlace.size(); ++p) {
            for (std::size_t i = 0; i < step.inPlace[p].size(); ++i) {
                if (!par_ || par_->interior(i)) {
                    gradientPv[i] += step.factor[p][fip_.region[i]] *
                                     step.inPlace[p][i].value();
                }
            }
        }
    }

    //! \brief Connect the parallel context (interior mask + reductions);
    //!        null in serial runs.
    void setParallel(const AdjointParallel<TypeTag>* par)
    { par_ = par; }

    //! \brief dJ_k/d(bhp of \p well) for the bhp objective; \p tEnd is the
    //!        substep end time [s] (window check).
    Scalar bhpGradient(const std::string& well, double dt, Scalar tEnd) const
    {
        if (kind_ == Kind::WellBhp && well == wellName_ &&
            bhpInWindow_(tEnd)) {
            return dt;
        }
        return 0.0;
    }

    //! \brief dJ_k/dq weight of one rate term given the current rate \p q.
    Scalar termWeight(const Simulator& simulator, const RateTerm& term,
                      double dt, Scalar q) const
    {
        const Scalar tEnd = simulator.time() + dt;
        if (!inWindow_(simulator, term, tEnd)) {
            return 0.0;
        }
        switch (term.type) {
        case TermType::Rate:
            return term.weight * dt;
        case TermType::MatchConst:
            return term.weight * 2.0 * dt * (q - term.targetRate);
        case TermType::MatchRef:
            return term.weight * 2.0 * dt *
                   (q - observedRate_(simulator, term, tEnd));
        }
        return 0.0;
    }

private:
    //! What a matchfip part counts in each cell.
    enum class FipQuantity { Component, FreeGas, DissolvedGas };

    //! One weighted part of the matchfip objective.
    struct FipPart
    {
        FipQuantity quantity{FipQuantity::Component};
        unsigned canonicalPhaseIdx{0};
        unsigned canonicalCompIdx{0};
        std::string keyword{};          //!< ROIP | RWIP | RGIP | RGIPG | RGIPL
        Scalar weight{1.0};
        std::vector<std::vector<Scalar>> obsValues;  //!< [region][time], SI
    };

    //! Whether the schedule has defined \p well at the report step being
    //! replayed. This asks the schedule and not the well state, which in a
    //! parallel run also lacks the wells of other ranks.
    static bool wellDefined_(const Simulator& simulator, const std::string& well)
    {
        return simulator.vanguard().schedule().hasWell(well, simulator.episodeIndex());
    }

    Scalar termValue_(const Simulator& simulator, const RateTerm& term,
                      double dt, Scalar q) const
    {
        const Scalar tEnd = simulator.time() + dt;
        if (!inWindow_(simulator, term, tEnd)) {
            return 0.0;
        }
        switch (term.type) {
        case TermType::Rate:
            return term.weight * dt * q;
        case TermType::MatchConst: {
            const Scalar diff = q - term.targetRate;
            return term.weight * dt * diff * diff;
        }
        case TermType::MatchRef: {
            const Scalar diff = q - observedRate_(simulator, term, tEnd);
            return term.weight * dt * diff * diff;
        }
        }
        return 0.0;
    }

    bool bhpInWindow_(Scalar tEnd) const
    {
        const Scalar tEndDays = tEnd / 86400.0;
        return tEndDays >= bhpWindowStartDays_ &&
               tEndDays <= bhpWindowEndDays_;
    }

    //! \brief Window check on the substep end time \p tEnd [s]. MatchRef
    //!        terms load their observations first so a defaulted window
    //!        (reference summary span) is in place before the check.
    bool inWindow_(const Simulator& simulator, const RateTerm& term,
                   Scalar tEnd) const
    {
        if (term.type == TermType::MatchRef && !term.loaded) {
            loadObservations_(simulator, term);
        }
        const Scalar tEndDays = tEnd / 86400.0;
        return tEndDays >= term.windowStartDays &&
               tEndDays <= term.windowEndDays;
    }

    //! \brief Observed rate (internal sign/units) at time \p t [s].
    Scalar observedRate_(const Simulator& simulator, const RateTerm& term,
                         Scalar t) const
    {
        if (!term.loaded) {
            loadObservations_(simulator, term);
        }
        const Scalar tDays = t / 86400.0;
        const auto& times = term.obsTimes;
        if (times.empty()) {
            OPM_THROW(std::runtime_error, "Empty observed curve");
        }
        if (tDays <= times.front() || tDays >= times.back()) {
            // Flat extrapolation outside the reference window silently
            // biases the misfit; say so once per term.
            if (!term.clampWarned) {
                term.clampWarned = true;
                OpmLog::warning(fmt::format(
                    "Adjoint matchref: simulation time {:.4g} days is outside "
                    "the reference summary window [{:.4g}, {:.4g}] days for "
                    "well {}; the observed rate is held constant there "
                    "(flat extrapolation)",
                    tDays, times.front(), times.back(), term.well));
            }
            return tDays <= times.front() ? term.obsValues.front()
                                          : term.obsValues.back();
        }
        const auto it = std::upper_bound(times.begin(), times.end(), tDays);
        const std::size_t hi = it - times.begin();
        const Scalar w = (tDays - times[hi - 1]) / (times[hi] - times[hi - 1]);
        return (1.0 - w) * term.obsValues[hi - 1] + w * term.obsValues[hi];
    }

    void loadObservations_(const Simulator& simulator, const RateTerm& term) const
    {
        const auto& schedule = simulator.vanguard().schedule();
        // The observations may be loaded before the schedule defines the well.
        const auto& well = wellDefined_(simulator, term.well)
            ? schedule.getWell(term.well, simulator.episodeIndex())
            : schedule.getWellatEnd(term.well);
        // Producers: W?PR keywords, internal rates negative.
        // Injectors:  W?IR keywords, internal rates positive.
        const bool producer = well.isProducer();
        const Scalar sign = producer ? -1.0 : 1.0;
        std::string keyword;
        if (term.canonicalPhaseIdx == FluidSystem::oilPhaseIdx) {
            keyword = producer ? "WOPR:" : "WOIR:";
        } else if (term.canonicalPhaseIdx == FluidSystem::waterPhaseIdx) {
            keyword = producer ? "WWPR:" : "WWIR:";
        } else {
            keyword = producer ? "WGPR:" : "WGIR:";
        }
        keyword += term.well;

        EclIO::ESmry summary(term.referenceCase);
        summary.loadData();
        const auto& time = summary.get("TIME");      // days
        const auto& rate = summary.get(keyword);     // file units, positive

        // Convert the file's rate unit to internal SI (m3/s).
        const std::string unit = summary.get_unit(keyword);
        Scalar toSi;
        if (unit == "SM3/DAY" || unit == "SM3/D" || unit == "M3/DAY") {
            toSi = 1.0 / 86400.0;
        } else if (unit == "MSCF/DAY" || unit == "MSCF/D") {
            toSi = 28.316846592 / 86400.0;   // 1 Mscf = 1000 ft^3
        } else if (unit == "STB/DAY" || unit == "STB/D") {
            toSi = 0.158987294928 / 86400.0;
        } else {
            OPM_THROW(std::runtime_error,
                      "Unsupported rate unit '" + unit +
                      "' in reference summary for " + keyword +
                      " (supported: SM3/DAY, MSCF/DAY, STB/DAY; reservoir-"
                      "volume units like RM3/DAY are a different quantity)");
        }

        term.obsTimes.assign(time.begin(), time.end());
        term.obsValues.resize(rate.size());
        for (std::size_t i = 0; i < rate.size(); ++i) {
            term.obsValues[i] = sign * static_cast<Scalar>(rate[i]) * toSi;
        }
        // Without a user-given window, restrict the term to the span of the
        // observed data: outside it there is no information, and a flat-
        // extrapolated misfit would silently bias J.
        if (!term.windowExplicit && !term.obsTimes.empty()) {
            term.windowStartDays = term.obsTimes.front();
            term.windowEndDays = term.obsTimes.back();
        }
        term.loaded = true;
    }

    void setPhase_(RateTerm& term, const std::string& phase) const
    {
        std::tie(term.canonicalPhaseIdx, term.canonicalCompIdx) =
            canonicalIndices_(phase);
    }

    //! \brief Canonical phase and component index of "oil|water|gas".
    static std::pair<unsigned, unsigned> canonicalIndices_(const std::string& phase)
    {
        if (phase == "oil") {
            return {FluidSystem::oilPhaseIdx, FluidSystem::oilCompIdx};
        }
        if (phase == "water") {
            return {FluidSystem::waterPhaseIdx, FluidSystem::waterCompIdx};
        }
        if (phase == "gas") {
            return {FluidSystem::gasPhaseIdx, FluidSystem::gasCompIdx};
        }
        OPM_THROW(std::runtime_error,
                  "Unknown phase '" + phase + "' in adjoint objective");
    }

    //! \brief Region summary keyword of a phase's fluid in place.
    static std::string fipKeyword_(const std::string& phase)
    {
        return phase == "oil" ? "ROIP" : phase == "water" ? "RWIP" : "RGIP";
    }

    //! \brief Parse the matchfip phase "<part>[*<w>][+<part>[*<w>]]...".
    static std::vector<FipPart> fipParts_(const std::string& spec)
    {
        std::vector<FipPart> parts;
        std::size_t pos = 0;
        while (true) {
            const auto plus = spec.find('+', pos);
            std::string name = spec.substr(pos, plus == std::string::npos
                                                ? std::string::npos : plus - pos);
            FipPart part;
            if (const auto star = name.find('*'); star != std::string::npos) {
                part.weight = std::stod(name.substr(star + 1));
                name.erase(star);
            }
            if (name == "gasfree" || name == "gasdissolved") {
                part.quantity = name == "gasfree" ? FipQuantity::FreeGas
                                                  : FipQuantity::DissolvedGas;
                part.canonicalPhaseIdx = FluidSystem::gasPhaseIdx;
                part.keyword = name == "gasfree" ? "RGIPG" : "RGIPL";
            } else {
                std::tie(part.canonicalPhaseIdx, part.canonicalCompIdx) =
                    canonicalIndices_(name);
                part.keyword = fipKeyword_(name);
            }
            parts.push_back(std::move(part));
            if (plus == std::string::npos) {
                return parts;
            }
            pos = plus + 1;
        }
    }

    //! \brief In place of \p part per bulk volume of one cell: the
    //!        component's storage term, or the gas in the gas phase or in
    //!        the liquid (the oil if active, else the water), as the
    //!        in-place reports split it.
    static Evaluation cellInPlace_(const FipPart& part,
                                   const IntensiveQuantities& iq,
                                   const Dune::FieldVector<Evaluation, numEq>& storage)
    {
        const auto& fs = iq.fluidState();
        const auto inPhase = [&](unsigned phaseIdx) {
            return fs.saturation(phaseIdx) * fs.invB(phaseIdx) * iq.porosity();
        };
        switch (part.quantity) {
        case FipQuantity::Component:
            return storage[Indices::conti0EqIdx +
                           FluidSystem::canonicalToActiveCompIdx(part.canonicalCompIdx)];
        case FipQuantity::FreeGas:
            return inPhase(FluidSystem::gasPhaseIdx);
        case FipQuantity::DissolvedGas:
            if (FluidSystem::phaseIsActive(FluidSystem::oilPhaseIdx)) {
                return FluidSystem::enableDissolvedGas()
                    ? Evaluation{fs.Rs() * inPhase(FluidSystem::oilPhaseIdx)}
                    : Evaluation{0.0};
            }
            return FluidSystem::enableDissolvedGasInWater()
                ? Evaluation{fs.Rsw() * inPhase(FluidSystem::waterPhaseIdx)}
                : Evaluation{0.0};
        }
        return Evaluation{0.0};
    }

    //! \brief The matchfip objective at substep \p k (state x_k, length
    //!        \p dt): its value, the per-cell in place with derivatives, and
    //!        per region the factor dJ_k/dV_r. Cached, so that the value and
    //!        both gradients of one substep share one pass over the cells.
    const auto& fipStep_(const Simulator& simulator, int k, double dt) const
    {
        auto& step = fipStepCache_;
        if (step.k == k && step.time == simulator.time()) {
            return step;
        }
        if (!fip_.loaded) {
            loadFip_(simulator);
        }
        step.k = k;
        step.time = simulator.time();
        step.value = 0.0;
        const std::size_t numRegions = fip_.present.size();
        const std::size_t numParts = fip_.parts.size();
        step.factor.assign(numParts, std::vector<Scalar>(numRegions, 0.0));
        step.inPlace.assign(numParts,
                            std::vector<Evaluation>(fip_.region.size(), Evaluation{0.0}));

        const Scalar tEndDays = (simulator.time() + dt) / 86400.0;
        if (tEndDays < fip_.windowStartDays || tEndDays > fip_.windowEndDays) {
            return step;
        }

        // In place of cell i: its storage term times its bulk volume, the
        // way the in-place reports count it (pore volume at the current
        // pressure; dissolved gas included).
        const auto& model = simulator.model();
        std::vector<std::vector<Scalar>> regionValue(numParts,
                                                     std::vector<Scalar>(numRegions, 0.0));
        IntensiveQuantities iq;
        Dune::FieldVector<Evaluation, numEq> storage;
        for (std::size_t i = 0; i < fip_.region.size(); ++i) {
            iq.update(simulator.problem(), model.solution(/*timeIdx=*/0)[i],
                      i, /*timeIdx=*/0);
            LocalResidual::template computeStorage<Evaluation>(storage, iq);
            for (std::size_t p = 0; p < numParts; ++p) {
                step.inPlace[p][i] = cellInPlace_(fip_.parts[p], iq, storage) *
                                     model.dofTotalVolume(i);
                if (!par_ || par_->interior(i)) {
                    regionValue[p][fip_.region[i]] += step.inPlace[p][i].value();
                }
            }
        }

        for (std::size_t p = 0; p < numParts; ++p) {
            const auto& part = fip_.parts[p];
            const Scalar w = fip_.weight * part.weight * dt;
            for (std::size_t r = 0; r < numRegions; ++r) {
                if (!fip_.present[r]) {
                    continue;
                }
                const Scalar value = par_ ? par_->sum(regionValue[p][r])
                                          : regionValue[p][r];
                const Scalar diff = value - fipObserved_(part, r, tEndDays);
                step.value += w * diff * diff;
                step.factor[p][r] = 2.0 * w * diff;
            }
        }
        return step;
    }

    //! \brief Observed in place of region \p r at \p tDays (linear in time,
    //!        held constant outside the reference span).
    Scalar fipObserved_(const FipPart& part, std::size_t r, Scalar tDays) const
    {
        const auto& times = fip_.obsTimes;
        const auto& values = part.obsValues[r];
        if (tDays <= times.front()) {
            return values.front();
        }
        if (tDays >= times.back()) {
            return values.back();
        }
        const std::size_t hi = std::upper_bound(times.begin(), times.end(), tDays)
                             - times.begin();
        const Scalar w = (tDays - times[hi - 1]) / (times[hi] - times[hi - 1]);
        return (1.0 - w) * values[hi - 1] + w * values[hi];
    }

    //! \brief Read \p part's region vectors from the reference summary, in SI.
    static void readFipPart_(const EclIO::ESmry& summary, std::size_t numRegions,
                             FipPart& part)
    {
        part.obsValues.assign(numRegions, {});
        for (std::size_t r = 0; r < numRegions; ++r) {
            const std::string key = part.keyword + ":" + std::to_string(r + 1);
            if (!summary.hasKey(key)) {
                continue;
            }
            const std::string unit = summary.get_unit(key);
            Scalar toSi;
            if (unit == "SM3") {
                toSi = 1.0;
            } else if (unit == "MSCF") {
                toSi = 28.316846592;
            } else if (unit == "STB") {
                toSi = 0.158987294928;
            } else {
                OPM_THROW(std::runtime_error,
                          "Unsupported unit '" + unit + "' of " + key +
                          " in the reference summary (supported: SM3, MSCF, STB)");
            }
            const auto& values = summary.get(key);
            part.obsValues[r].resize(values.size());
            std::ranges::transform(values, part.obsValues[r].begin(),
                                   [toSi](float v) { return static_cast<Scalar>(v) * toSi; });
        }
    }

    //! \brief Read FIPNUM and the reference run's R?IP:<r> vectors.
    void loadFip_(const Simulator& simulator) const
    {
        for (const auto& part : fip_.parts) {
            if (!FluidSystem::phaseIsActive(part.canonicalPhaseIdx)) {
                OPM_THROW(std::runtime_error,
                          "Adjoint objective matchfip: phase is not active in this model");
            }
        }
        EclIO::ESmry summary(fip_.referenceCase);
        summary.loadData();
        const auto& time = summary.get("TIME");  // days
        fip_.obsTimes.assign(time.begin(), time.end());
        if (fip_.obsTimes.empty()) {
            OPM_THROW(std::runtime_error,
                      "Adjoint objective matchfip: empty reference summary " +
                      fip_.referenceCase);
        }

        // Regions 1..R; R from the reference keys. A region the reference
        // does not report gets no observation and must not occur here.
        std::size_t numRegions = 0;
        for (const auto& part : fip_.parts) {
            for (const auto& key : summary.keywordList(part.keyword + ":*")) {
                numRegions = std::max<std::size_t>(numRegions,
                                                   std::stoul(key.substr(part.keyword.size() + 1)));
            }
        }
        for (auto& part : fip_.parts) {
            readFipPart_(summary, numRegions, part);
        }

        const auto& fipnum = simulator.vanguard().eclState().fieldProps().get_int("FIPNUM");
        const std::size_t numCells = simulator.model().numGridDof();
        if (fipnum.size() != numCells) {
            OPM_THROW(std::runtime_error, fmt::format(
                      "Adjoint objective matchfip: FIPNUM has {} values for "
                      "{} cells", fipnum.size(), numCells));
        }
        fip_.region.resize(numCells);
        std::vector<Scalar> cellCount(numRegions, 0.0);
        for (std::size_t i = 0; i < numCells; ++i) {
            const int r = fipnum[i] - 1;
            for (const auto& part : fip_.parts) {
                if (r < 0 || static_cast<std::size_t>(r) >= numRegions ||
                    part.obsValues[r].empty()) {
                    OPM_THROW(std::runtime_error, fmt::format(
                              "Adjoint objective matchfip: FIPNUM region {} has no "
                              "{} vector in the reference summary {}", fipnum[i],
                              part.keyword, fip_.referenceCase));
                }
            }
            fip_.region[i] = r;
            if (!par_ || par_->interior(i)) {
                cellCount[r] += 1.0;
            }
        }
        // Only regions that have cells here are matched.
        fip_.present.resize(numRegions);
        for (std::size_t r = 0; r < numRegions; ++r) {
            fip_.present[r] = (par_ ? par_->sum(cellCount[r]) : cellCount[r]) > 0.0;
        }

        // Without a user-given window, match only over the reference span.
        if (!fip_.windowExplicit) {
            fip_.windowStartDays = fip_.obsTimes.front();
            fip_.windowEndDays = fip_.obsTimes.back();
        }
        fip_.loaded = true;
    }

    //! \brief Expand exact names and shell patterns against the schedule;
    //!        deduplicated, schedule-independent stable order (sorted).
    static std::vector<std::string>
    expandWells_(const std::vector<std::string>& entries,
                 const Schedule& schedule)
    {
        std::set<std::string> names;
        for (const auto& entry : entries) {
            if (entry.find_first_of("*?") != std::string::npos) {
                const auto matches = schedule.wellNames(entry);
                if (matches.empty()) {
                    OPM_THROW(std::runtime_error,
                              "Adjoint objective well pattern '" + entry +
                              "' matches no well in the schedule");
                }
                names.insert(matches.begin(), matches.end());
            } else {
                if (!schedule.hasWell(entry)) {
                    OPM_THROW(std::runtime_error,
                              "Adjoint objective well '" + entry +
                              "' is not in the schedule");
                }
                names.insert(entry);
            }
        }
        return {names.begin(), names.end()};
    }

    static std::string termLabel_(const RateTerm& term,
                                  const std::string& phase)
    {
        const char* type = term.type == TermType::Rate ? "rate"
                         : term.type == TermType::MatchConst ? "match"
                         : "matchref";
        return std::string(type) + ":" + term.well + ":" + phase;
    }

    //! \brief Global number of interior cells (cached), for the
    //!        pressure-average denominator.
    Scalar globalNumCells_(const Simulator& simulator) const
    {
        if (globalNumCells_cached_ < 0) {
            const auto& solution = simulator.model().solution(/*timeIdx=*/0);
            Scalar localInterior = 0.0;
            for (std::size_t i = 0; i < solution.size(); ++i) {
                if (!par_ || par_->interior(i)) {
                    localInterior += 1.0;
                }
            }
            globalNumCells_cached_ = par_ ? par_->sum(localInterior)
                                          : localInterior;
        }
        return globalNumCells_cached_;
    }

    //! matchfip objective: FIPNUM regions against a reference summary.
    struct FipMatch
    {
        std::vector<FipPart> parts{};
        std::string referenceCase{};
        Scalar weight{1.0};
        Scalar windowStartDays{-std::numeric_limits<Scalar>::max()};
        Scalar windowEndDays{std::numeric_limits<Scalar>::max()};
        bool windowExplicit{false};
        // loaded on first use
        bool loaded{false};
        std::vector<int> region;                     //!< 0-based, per local cell
        std::vector<bool> present;                   //!< region has cells
        std::vector<Scalar> obsTimes;                //!< days
    };

    //! One substep of the matchfip objective (see fipStep_).
    struct FipStep
    {
        int k{-1};
        double time{0.0};
        Scalar value{0.0};
        std::vector<std::vector<Scalar>> factor;       //!< [part][region] dJ_k/dV_r
        std::vector<std::vector<Evaluation>> inPlace;  //!< [part][local cell], d/dx_i
    };

    Kind kind_{Kind::PressureAverage};
    mutable FipMatch fip_;
    mutable FipStep fipStepCache_;
    std::string wellName_{};           //!< bhp objective
    Scalar bhpWindowStartDays_{-std::numeric_limits<Scalar>::max()};
    Scalar bhpWindowEndDays_{std::numeric_limits<Scalar>::max()};
    std::vector<RateTerm> terms_;      //!< rate-family objectives
    mutable std::vector<Scalar> termValues_;  //!< per-term J accumulators
    const AdjointParallel<TypeTag>* par_{nullptr};
    mutable Scalar globalNumCells_cached_{-1};
};

} // namespace Opm

#endif // OPM_ADJOINT_OBJECTIVE_HPP
