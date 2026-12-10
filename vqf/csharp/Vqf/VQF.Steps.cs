// SPDX-FileCopyrightText: 2021 Daniel Laidig <laidig@control.tu-berlin.de>
// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

// Algorithm steps shared by the real-time (VQF) and the offline (OfflineVQF) implementation. In the C++ code, these
// steps are written out in both places; keep them identical to the C++ code when porting fixes.
public partial class VQF
{
    internal const double Eps = 2.220446049250313e-16; // machine epsilon (std::numeric_limits<double>::epsilon())
    internal const double Pi = Math.PI;
    private const double Sqrt2 = 1.41421356237309504880168872420969808;

    /// <summary>
    /// Gyroscope strapdown integration step: quat = quat ⊗ [cos(|ω|Ts/2), sin(|ω|Ts/2) ω/|ω|].
    /// </summary>
    internal static void GyrStep(Span<double> quat, ReadOnlySpan<double> gyrNoBias, double ts)
    {
        double gyrNorm = Norm(gyrNoBias);
        double angle = gyrNorm * ts;
        if (gyrNorm > Eps)
        {
            double c = Math.Cos(angle / 2);
            double s = Math.Sin(angle / 2) / gyrNorm;
            Span<double> gyrStepQuat = stackalloc double[4];
            gyrStepQuat[0] = c;
            gyrStepQuat[1] = s * gyrNoBias[0];
            gyrStepQuat[2] = s * gyrNoBias[1];
            gyrStepQuat[3] = s * gyrNoBias[2];
            QuatMultiply(quat, gyrStepQuat, quat);
            Normalize(quat);
        }
    }

    /// <summary>
    /// Inclination correction step: transforms the filtered acceleration from the inertial frame to the 6D earth
    /// frame, normalizes it and updates the inclination correction quaternion.
    /// </summary>
    /// <param name="accQuat">inclination correction quaternion (updated in-place)</param>
    /// <param name="accI">filtered acceleration in the inertial frame</param>
    /// <param name="accEarth">output: normalized acceleration in the 6D earth frame before the correction</param>
    internal static void InclinationCorrection(Span<double> accQuat, ReadOnlySpan<double> accI, Span<double> accEarth)
    {
        // transform to 6D earth frame and normalize
        QuatRotate(accQuat, accI, accEarth);
        Normalize(accEarth);

        // inclination correction
        Span<double> accCorrQuat = stackalloc double[4];
        double qW = Math.Sqrt((accEarth[2] + 1) / 2);
        if (qW > 1e-6)
        {
            accCorrQuat[0] = qW;
            accCorrQuat[1] = 0.5 * accEarth[1] / qW;
            accCorrQuat[2] = -0.5 * accEarth[0] / qW;
            accCorrQuat[3] = 0;
        }
        else
        {
            // to avoid numeric issues when acc is close to [0 0 -1], i.e. the correction step is close
            // (<= 0.00011°) to 180°:
            accCorrQuat[0] = 0;
            accCorrQuat[1] = 1;
            accCorrQuat[2] = 0;
            accCorrQuat[3] = 0;
        }
        QuatMultiply(accCorrQuat, accQuat, accQuat);
        Normalize(accQuat);
    }

    /// <summary>
    /// Calculates the gain of the heading correction step, including magnetic disturbance rejection and fast initial
    /// convergence.
    /// </summary>
    /// <param name="kMag">nominal gain (see <see cref="VQFCoefficients.KMag"/>)</param>
    /// <param name="magDistDetected">true if a magnetic disturbance is currently detected</param>
    /// <param name="ts">magnetometer sampling time in seconds</param>
    /// <param name="parameters">filter parameters</param>
    /// <param name="magRejectT">duration for which the magnetic field was rejected (updated)</param>
    /// <param name="kMagInit">gain used to ensure fast initial convergence (updated)</param>
    /// <returns>the gain to use for the current sample</returns>
    internal static double HeadingCorrectionGain(double kMag, bool magDistDetected, double ts, VQFParams parameters,
        ref double magRejectT, ref double kMagInit)
    {
        double k = kMag;

        if (parameters.MagDistRejectionEnabled)
        {
            // magnetic disturbance rejection
            if (magDistDetected)
            {
                if (magRejectT <= parameters.MagMaxRejectionTime)
                {
                    magRejectT += ts;
                    k = 0;
                }
                else
                {
                    k /= parameters.MagRejectionFactor;
                }
            }
            else
            {
                magRejectT = Math.Max(magRejectT - (parameters.MagRejectionFactor * ts), 0.0);
            }
        }

        // ensure fast initial convergence
        if (kMagInit != 0.0)
        {
            // make sure that the gain k is at least 1/N, N=1,2,3,... in the first few samples
            if (k < kMagInit)
            {
                k = kMagInit;
            }

            // iterative expression to calculate 1/N
            kMagInit /= kMagInit + 1;

            // disable if t > tauMag
            if (kMagInit * parameters.TauMag < ts)
            {
                kMagInit = 0.0;
            }
        }

        return k;
    }

    /// <summary>
    /// Wraps an angle (in rad) that is at most 2π outside of the range [-π, π] into this range.
    /// </summary>
    internal static double WrapToPi(double angle)
    {
        return angle switch
        {
            > Pi => angle - (2 * Pi),
            < -Pi => angle + (2 * Pi),
            _ => angle,
        };
    }

    /// <summary>
    /// Largest absolute row sum of a 3x3 matrix, an upper bound of the largest eigenvalue (Gershgorin circle theorem).
    /// </summary>
    internal static double MaxAbsRowSum(ReadOnlySpan<double> m)
    {
        double sum1 = Math.Abs(m[0]) + Math.Abs(m[1]) + Math.Abs(m[2]);
        double sum2 = Math.Abs(m[3]) + Math.Abs(m[4]) + Math.Abs(m[5]);
        double sum3 = Math.Abs(m[6]) + Math.Abs(m[7]) + Math.Abs(m[8]);
        return Math.Max(Math.Max(sum1, sum2), sum3);
    }

    private static double Square(double x) => x * x;
}
