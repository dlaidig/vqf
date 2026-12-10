// SPDX-FileCopyrightText: 2021 Daniel Laidig <laidig@control.tu-berlin.de>
// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

// Low-pass filter helpers (first-order filter gain and second-order Butterworth filter).
public partial class VQF
{
    /// <summary>
    /// Calculates the gain for a first-order low-pass filter from the 1/e time constant.
    /// </summary>
    /// <remarks>
    /// k = 1 - exp(-Ts/τ). The cutoff frequency of the resulting filter is f_c = 1 / (2π τ).
    /// </remarks>
    /// <param name="tau">time constant τ in seconds - use -1 to disable update (k=0) or 0 to obtain unfiltered
    /// values (k=1)</param>
    /// <param name="ts">sampling time in seconds</param>
    /// <returns>filter gain k</returns>
    internal static double GainFromTau(double tau, double ts)
    {
        ThrowHelper.ThrowIfNotPositive(ts, nameof(ts), "Sampling time must be positive.");
        return tau switch
        {
            < 0.0 => 0, // k=0 for negative tau (disable update)
            0.0 => 1, // k=1 for tau=0
            _ => 1 - Math.Exp(-ts / tau), // fc = 1/(2*pi*tau)
        };
    }

    /// <summary>
    /// Calculates coefficients for a second-order Butterworth low-pass filter.
    /// </summary>
    /// <remarks>
    /// The filter is parametrized via the time constant of the dampened, non-oscillating part of step response
    /// and the resulting cutoff frequency is f_c = √2 / (2π τ). When τ &lt; Ts/2 (which corresponds to f_c
    /// exceeding 90 % of the Nyquist frequency), a direct passthrough fallback is used to prevent instability.
    /// </remarks>
    /// <param name="tau">time constant τ in seconds</param>
    /// <param name="ts">sampling time in seconds</param>
    /// <param name="outB">output buffer for numerator coefficients (3 elements)</param>
    /// <param name="outA">output buffer for denominator coefficients without a0 = 1 (2 elements)</param>
    internal static void FilterCoeffs(double tau, double ts, Span<double> outB, Span<double> outA)
    {
        ThrowHelper.ThrowIfNotPositive(tau, nameof(tau), "Time constant must be positive.");
        ThrowHelper.ThrowIfNotPositive(ts, nameof(ts), "Sampling time must be positive.");

        // disable filter and use direct passthrough when tau < Ts/2 to avoid instability
        // (this corresponds to fc exceeding 90% of the Nyquist frequency)
        if (tau < ts / 2)
        {
            outB[0] = 1;
            outB[1] = 0;
            outB[2] = 0;
            outA[0] = 0;
            outA[1] = 0;
            return;
        }

        // second order Butterworth filter based on https://stackoverflow.com/a/52764064
        double fc = (Sqrt2 / (2.0 * Pi)) / tau; // time constant of dampened, non-oscillating part of step response
        double c = Math.Tan(Pi * fc * ts);
        double d = c * c + Math.Sqrt(2) * c + 1;
        double b0 = c * c / d;
        outB[0] = b0;
        outB[1] = 2 * b0;
        outB[2] = b0;
        // a0 = 1.0
        outA[0] = 2 * (c * c - 1) / d; // a1
        outA[1] = (1 - Math.Sqrt(2) * c + c * c) / d; // a2
    }

    /// <summary>
    /// Calculates the initial filter state for a given steady-state value.
    /// </summary>
    /// <param name="x0">steady state value</param>
    /// <param name="b">numerator coefficients</param>
    /// <param name="a">denominator coefficients (without a0 = 1)</param>
    /// <param name="output">output buffer for filter state (2 elements)</param>
    internal static void FilterInitialState(double x0, ReadOnlySpan<double> b, ReadOnlySpan<double> a,
        Span<double> output)
    {
        // initial state for steady state (equivalent to scipy.signal.lfilter_zi, obtained by setting y=x=x0 in the
        // filter update equation)
        output[0] = x0 * (1 - b[0]);
        output[1] = x0 * (b[2] - a[1]);
    }

    /// <summary>
    /// Adjusts the filter state when changing coefficients.
    /// </summary>
    /// <remarks>
    /// This method assumes that the filter is currently in a steady state, i.e. the last input values and the last
    /// output values are all equal. Based on this, the filter state is adjusted to new filter coefficients so that
    /// the output does not jump.
    /// </remarks>
    /// <param name="lastY">last filter output values (N elements)</param>
    /// <param name="bOld">previous numerator coefficients</param>
    /// <param name="aOld">previous denominator coefficients (without a0 = 1)</param>
    /// <param name="bNew">new numerator coefficients</param>
    /// <param name="aNew">new denominator coefficients (without a0 = 1)</param>
    /// <param name="state">filter state (N*2 elements, will be modified)</param>
    internal static void FilterAdaptStateForCoeffChange(ReadOnlySpan<double> lastY, ReadOnlySpan<double> bOld,
        ReadOnlySpan<double> aOld, ReadOnlySpan<double> bNew, ReadOnlySpan<double> aNew, Span<double> state)
    {
        if (double.IsNaN(state[0]))
        {
            return;
        }
        for (int i = 0; i < lastY.Length; i++)
        {
            state[2 * i] += (bOld[0] - bNew[0]) * lastY[i];
            state[1 + (2 * i)] += (bOld[1] - bNew[1] - aOld[0] + aNew[0]) * lastY[i];
        }
    }

    /// <summary>
    /// Performs a filter step for a scalar value.
    /// </summary>
    /// <param name="x">input value</param>
    /// <param name="b">numerator coefficients</param>
    /// <param name="a">denominator coefficients (without a0 = 1)</param>
    /// <param name="state">filter state (2 elements, will be modified)</param>
    /// <returns>filtered value</returns>
    internal static double FilterStep(double x, ReadOnlySpan<double> b, ReadOnlySpan<double> a, Span<double> state)
    {
        // difference equations based on scipy.signal.lfilter documentation
        // assumes that a0 == 1.0
        double y = b[0] * x + state[0];
        state[0] = b[1] * x - a[0] * y + state[1];
        state[1] = b[2] * x - a[1] * y;
        return y;
    }

    /// <summary>
    /// Performs filter step for vector-valued signal with averaging-based initialization.
    /// </summary>
    /// <remarks>
    /// During the first τ seconds, the filter output is the mean of the previous samples. At t=τ, the initial
    /// conditions for the low-pass filter are calculated based on the current mean value and from then on, regular
    /// filtering with the rational transfer function described by the coefficients b and a is performed.
    /// </remarks>
    /// <param name="x">input values (N elements, N &gt;= 2)</param>
    /// <param name="tau">filter time constant τ in seconds (used for initialization)</param>
    /// <param name="ts">sampling time in seconds (used for initialization)</param>
    /// <param name="b">numerator coefficients</param>
    /// <param name="a">denominator coefficients (without a0 = 1)</param>
    /// <param name="state">filter state (N*2 elements, will be modified)</param>
    /// <param name="output">output buffer for filtered values (N elements, may alias <paramref name="x"/>)</param>
    internal static void FilterVec(ReadOnlySpan<double> x, double tau, double ts, ReadOnlySpan<double> b,
        ReadOnlySpan<double> a, Span<double> state, Span<double> output)
    {
        int n = x.Length;
        if (n < 2)
        {
            throw new ArgumentException("At least 2 elements are required.", nameof(x));
        }

        // to avoid depending on a single sample, average the first samples (for duration tau)
        // and then use this average to calculate the filter initial state
        if (double.IsNaN(state[0])) // initialization phase
        {
            if (double.IsNaN(state[1])) // first sample
            {
                state[1] = 0; // state[1] is used to store the sample count
                for (int i = 0; i < n; i++)
                {
                    state[2 + i] = 0; // state[2+i] is used to store the sum
                }
            }
            state[1]++;
            for (int i = 0; i < n; i++)
            {
                state[2 + i] += x[i];
                output[i] = state[2 + i] / state[1];
            }
            if (state[1] * ts >= tau)
            {
                for (int i = 0; i < n; i++)
                {
                    FilterInitialState(output[i], b, a, state.Slice(2 * i, 2));
                }
            }
            return;
        }

        for (int i = 0; i < n; i++)
        {
            output[i] = FilterStep(x[i], b, a, state.Slice(2 * i, 2));
        }
    }
}
