// SPDX-FileCopyrightText: 2021 Daniel Laidig <laidig@control.tu-berlin.de>
// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

using System.Runtime.InteropServices;

namespace Vqf;

/// <summary>
/// Offline variant of the Versatile Quaternion-based Filter for IMU Orientation Estimation.
/// </summary>
/// <remarks>
/// <para>
/// This class implements the offline variant of the orientation estimation filter described in the following
/// publication: D. Laidig and T. Seel. "VQF: Highly Accurate IMU Orientation Estimation with Bias Estimation and
/// Magnetic Disturbance Rejection." Information Fusion 2023, 91, 187--204. doi:10.1016/j.inffus.2022.10.014.
/// </para>
/// <para>
/// The filter can perform simultaneous 6D (magnetometer-free) and 9D (gyr+acc+mag) sensor fusion and can also be
/// used without magnetometer data. It performs rest detection, gyroscope bias estimation during rest and motion, and
/// magnetic disturbance detection and rejection.
/// </para>
/// <para>
/// The offline variant makes use of the fact that the whole data is available and performs acausal signal
/// processing, i.e. future samples are used to calculate the current estimate. All data must have the same sampling
/// rate.
/// </para>
/// </remarks>
public static class OfflineVQF
{
    /// <summary>
    /// Runs the offline orientation estimation with magnetometer data (9D).
    /// </summary>
    /// <param name="gyr">gyroscope measurements in rad/s</param>
    /// <param name="acc">accelerometer measurements in m/s² (same length as <paramref name="gyr"/>)</param>
    /// <param name="mag">magnetometer measurements in arbitrary units (same length as <paramref name="gyr"/>, or
    /// empty for magnetometer-free estimation)</param>
    /// <param name="ts">sampling time in seconds</param>
    /// <param name="parameters">parameters (null to use the default parameters)</param>
    /// <returns>
    /// the estimation results for every sample; if <paramref name="mag"/> is empty, <see cref="VQFBatchResult.Quat9D"/>,
    /// <see cref="VQFBatchResult.Delta"/> and <see cref="VQFBatchResult.MagDistDetected"/> are null
    /// </returns>
    public static VQFBatchResult Run(ReadOnlySpan<Vector3D> gyr, ReadOnlySpan<Vector3D> acc,
        ReadOnlySpan<Vector3D> mag, double ts, VQFParams? parameters = null)
    {
        ThrowHelper.ValidateBatchArguments(gyr, acc, mag);
        ThrowHelper.ThrowIfNotPositive(ts, nameof(ts), "Sampling time must be positive.");
        int n = gyr.Length;
        bool hasMag = !mag.IsEmpty;
        var result = VQFBatchResult.Allocate(n, hasMag);
        if (n == 0)
        {
            return result;
        }

        // the algorithm works on flat [x0, y0, z0, x1, ...] buffers, reinterpret the vectors without copying
        Run(MemoryMarshal.Cast<Vector3D, double>(gyr), MemoryMarshal.Cast<Vector3D, double>(acc),
            MemoryMarshal.Cast<Vector3D, double>(mag), n, ts, parameters ?? new VQFParams(),
            MemoryMarshal.Cast<QuaternionD, double>(result.Quat6D.AsSpan()),
            hasMag ? MemoryMarshal.Cast<QuaternionD, double>(result.Quat9D.AsSpan()) : new double[n * 4],
            hasMag ? result.Delta : new double[n],
            MemoryMarshal.Cast<Vector3D, double>(result.Bias.AsSpan()),
            result.BiasSigma, result.RestDetected,
            hasMag ? result.MagDistDetected : new bool[n]);
        return result;
    }

    /// <summary>
    /// Runs the offline orientation estimation without magnetometer data (6D).
    /// </summary>
    /// <param name="gyr">gyroscope measurements in rad/s</param>
    /// <param name="acc">accelerometer measurements in m/s² (same length as <paramref name="gyr"/>)</param>
    /// <param name="ts">sampling time in seconds</param>
    /// <param name="parameters">parameters (null to use the default parameters)</param>
    /// <returns>the estimation results for every sample (without the 9D outputs)</returns>
    public static VQFBatchResult Run(ReadOnlySpan<Vector3D> gyr, ReadOnlySpan<Vector3D> acc, double ts,
        VQFParams? parameters = null) => Run(gyr, acc, [], ts, parameters);

    private static void Run(ReadOnlySpan<double> gyr, ReadOnlySpan<double> acc, ReadOnlySpan<double> mag, int n,
        double ts, VQFParams parameters, Span<double> quat6D, Span<double> quat9D, Span<double> delta,
        Span<double> bias, Span<double> biasSigma, Span<bool> rest, Span<bool> magDist)
    {
        bool hasMag = !mag.IsEmpty;

        // run real-time VQF implementation in forward direction
        var vqf = new VQF(parameters, ts);
        double[] biasPInv1 = new double[n * 9];
        for (int i = 0; i < n; i++)
        {
            if (hasMag)
            {
                vqf.Update(gyr.Slice(3 * i, 3), acc.Slice(3 * i, 3), mag.Slice(3 * i, 3));
            }
            else
            {
                vqf.Update(gyr.Slice(3 * i, 3), acc.Slice(3 * i, 3));
            }
            rest[i] = vqf.RestDetected;
            magDist[i] = vqf.MagDistDetected;
            vqf.StateReference.Bias.AsSpan().CopyTo(bias.Slice(3 * i, 3));
            _ = VQF.Matrix3Inv(vqf.StateReference.BiasP, biasPInv1.AsSpan(9 * i, 9));
        }

        // run real-time VQF implementation in backward direction
        vqf.ResetState();
        Span<double> tempGyr = stackalloc double[3];
        Span<double> bias2 = stackalloc double[3];
        Span<double> biasPInv2 = stackalloc double[9];
        for (int i = n - 1; i >= 0; i--)
        {
            tempGyr[0] = -gyr[3 * i];
            tempGyr[1] = -gyr[(3 * i) + 1];
            tempGyr[2] = -gyr[(3 * i) + 2];
            if (hasMag)
            {
                vqf.Update(tempGyr, acc.Slice(3 * i, 3), mag.Slice(3 * i, 3));
            }
            else
            {
                vqf.Update(tempGyr, acc.Slice(3 * i, 3));
            }
            rest[i] = rest[i] || vqf.RestDetected;
            magDist[i] = magDist[i] && vqf.MagDistDetected;

            vqf.StateReference.Bias.AsSpan().CopyTo(bias2);
            _ = VQF.Matrix3Inv(vqf.StateReference.BiasP, biasPInv2);

            Span<double> b = bias.Slice(3 * i, 3);
            Span<double> pInv = biasPInv1.AsSpan(9 * i, 9);

            // determine bias estimate by averaging both estimates via the covariances
            // P_1^-1 * b_1
            Matrix3MultiplyVec(pInv, b, b);
            // P_2^-1 * b_2
            Matrix3MultiplyVec(biasPInv2, bias2, bias2);
            // P_1^-1 * b_1 - P_2^-1 * b_2
            b[0] -= bias2[0];
            b[1] -= bias2[1];
            b[2] -= bias2[2];
            // (P_1^-1 + P_2^-1)^-1
            for (int j = 0; j < 9; j++)
            {
                pInv[j] += biasPInv2[j];
            }
            _ = VQF.Matrix3Inv(pInv, pInv);
            // (P_1^-1 + P_2^-1)^-1 * (P_1^-1 * b_1 - P_2^-1 * b_2)
            Matrix3MultiplyVec(pInv, b, b);

            // determine bias estimation uncertainty based on new covariance (P_1^-1 + P_2^-1)^-1
            // (cf. VQF.GetBiasEstimate)
            double p = VQF.MaxAbsRowSum(pInv);
            // note: same as in the C++ implementation, the limit is not converted from °/s to rad/s
            biasSigma[i] = Math.Min(Math.Sqrt(p) * (VQF.Pi / 100.0 / 180.0), parameters.BiasSigmaInit);
        }

        // perform gyroscope integration
        double[] quat3D = new double[n * 4];
        IntegrateGyr(gyr, bias, n, ts, quat3D);

        // transform acc to inertial frame
        double[] accI = new double[n * 3];
        for (int i = 0; i < n; i++)
        {
            VQF.QuatRotate(quat3D.AsSpan(4 * i, 4), acc.Slice(3 * i, 3), accI.AsSpan(3 * i, 3));
        }

        // filter acc in inertial frame
        LowpassButterFiltfilt(accI, n, ts, parameters.TauAcc);

        // inclination correction
        AccCorrection(quat3D, accI, n, quat6D);

        // heading correction
        if (hasMag)
        {
            CalculateDelta(quat6D, mag, n, delta);
            FilterDelta(magDist, n, ts, parameters, backward: false, delta); // forward direction
            FilterDelta(magDist, n, ts, parameters, backward: true, delta); // backward direction
            for (int i = 0; i < n; i++)
            {
                VQF.QuatApplyDelta(quat6D.Slice(4 * i, 4), delta[i], quat9D.Slice(4 * i, 4));
            }
        }
        else
        {
            delta.Clear();
            quat9D.Clear();
        }
    }

    private static void Matrix3MultiplyVec(ReadOnlySpan<double> inR, ReadOnlySpan<double> inV, Span<double> output)
    {
        double x = (inR[0] * inV[0]) + (inR[1] * inV[1]) + (inR[2] * inV[2]);
        double y = (inR[3] * inV[0]) + (inR[4] * inV[1]) + (inR[5] * inV[2]);
        double z = (inR[6] * inV[0]) + (inR[7] * inV[1]) + (inR[8] * inV[2]);
        output[0] = x;
        output[1] = y;
        output[2] = z;
    }

    private static void IntegrateGyr(ReadOnlySpan<double> gyr, ReadOnlySpan<double> bias, int n, double ts,
        Span<double> output)
    {
        Span<double> q = stackalloc double[] { 1, 0, 0, 0 };
        Span<double> gyrNoBias = stackalloc double[3];
        for (int i = 0; i < n; i++)
        {
            gyrNoBias[0] = gyr[3 * i] - bias[3 * i];
            gyrNoBias[1] = gyr[(3 * i) + 1] - bias[(3 * i) + 1];
            gyrNoBias[2] = gyr[(3 * i) + 2] - bias[(3 * i) + 2];
            VQF.GyrStep(q, gyrNoBias, ts);
            q.CopyTo(output.Slice(4 * i, 4));
        }
    }

    private static void LowpassButterFiltfilt(double[] accI, int n, double ts, double tau)
    {
        Span<double> b = stackalloc double[3];
        Span<double> a = stackalloc double[2];
        Span<double> state = stackalloc double[3 * 2];

        VQF.FilterCoeffs(tau, ts, b, a);

        // forward filter
        state.Fill(double.NaN); // let FilterVec average the first samples
        for (int i = 0; i < n; i++)
        {
            Span<double> sample = accI.AsSpan(3 * i, 3);
            VQF.FilterVec(sample, tau, ts, b, a, state, sample);
        }

        // backward filter
        for (int j = 0; j < 3; j++)
        {
            // calculate initial state based on last sample
            VQF.FilterInitialState(accI[(3 * n) - 3 + j], b, a, state.Slice(2 * j, 2));
        }
        for (int i = n - 1; i >= 0; i--)
        {
            Span<double> sample = accI.AsSpan(3 * i, 3);
            VQF.FilterVec(sample, tau, ts, b, a, state, sample);
        }
    }

    private static void AccCorrection(ReadOnlySpan<double> quat3D, ReadOnlySpan<double> accI, int n,
        Span<double> quat6D)
    {
        Span<double> accQuat = stackalloc double[] { 1, 0, 0, 0 };
        Span<double> accEarth = stackalloc double[3];

        for (int i = 0; i < n; i++)
        {
            // transform acc from inertial frame to 6D earth frame, normalize and perform inclination correction
            VQF.InclinationCorrection(accQuat, accI.Slice(3 * i, 3), accEarth);

            // calculate output quaternion
            VQF.QuatMultiply(accQuat, quat3D.Slice(4 * i, 4), quat6D.Slice(4 * i, 4));
        }
    }

    private static void CalculateDelta(ReadOnlySpan<double> quat6D, ReadOnlySpan<double> mag, int n,
        Span<double> delta)
    {
        Span<double> magEarth = stackalloc double[3];

        for (int i = 0; i < n; i++)
        {
            // bring magnetometer measurement into 6D earth frame
            VQF.QuatRotate(quat6D.Slice(4 * i, 4), mag.Slice(3 * i, 3), magEarth);

            // calculate disagreement angle based on current magnetometer measurement
            delta[i] = Math.Atan2(magEarth[0], magEarth[1]);
        }
    }

    private static void FilterDelta(ReadOnlySpan<bool> magDist, int n, double ts, VQFParams parameters,
        bool backward, Span<double> delta)
    {
        double d = backward ? delta[n - 1] : delta[0];
        double kMag = VQF.GainFromTau(parameters.TauMag, ts);
        double kMagInit = 1.0;
        double magRejectT = 0;

        for (int i = 0; i < n; i++)
        {
            int j = backward ? n - i - 1 : i;

            // make sure the disagreement angle is in the range [-pi, pi]
            double disAngle = VQF.WrapToPi(delta[j] - d);

            // magnetic disturbance rejection and fast initial convergence
            double k = VQF.HeadingCorrectionGain(kMag, magDist[j], ts, parameters, ref magRejectT, ref kMagInit);

            // first-order filter step and make sure delta is in the range [-pi, pi]
            d = VQF.WrapToPi(d + (k * disAngle));

            // write output back into delta array
            delta[j] = d;
        }
    }
}
