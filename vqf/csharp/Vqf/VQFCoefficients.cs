// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

/// <summary>
/// Coefficients used by the <see cref="VQF"/> class.
/// </summary>
/// <remarks>
/// Coefficients are values that depend on the parameters and the sampling times, but do not change during
/// update steps. They are calculated when the <see cref="VQF"/> object is created and updated by
/// <see cref="VQF.SetTauAcc"/> and <see cref="VQF.SetTauMag"/>.
/// </remarks>
public sealed class VQFCoefficients
{
    /// <summary>Sampling time of the gyroscope measurements (in seconds).</summary>
    public double GyrTs { get; internal set; }

    /// <summary>Sampling time of the accelerometer measurements (in seconds).</summary>
    public double AccTs { get; internal set; }

    /// <summary>Sampling time of the magnetometer measurements (in seconds).</summary>
    public double MagTs { get; internal set; }

    /// <summary>Numerator coefficients of the acceleration low-pass filter.</summary>
    public double[] AccLpB { get; private set; } = new double[3];

    /// <summary>Denominator coefficients of the acceleration low-pass filter (without a0 = 1).</summary>
    public double[] AccLpA { get; private set; } = new double[2];

    /// <summary>Gain of the first-order filter used for heading correction.</summary>
    public double KMag { get; internal set; }

    /// <summary>Variance of the initial gyroscope bias estimate.</summary>
    public double BiasP0 { get; internal set; }

    /// <summary>System noise variance used in gyroscope bias estimation.</summary>
    public double BiasV { get; internal set; }

    /// <summary>Measurement noise variance for the motion gyroscope bias estimation update.</summary>
    public double BiasMotionW { get; internal set; }

    /// <summary>
    /// Measurement noise variance for the motion gyroscope bias estimation update in vertical direction.
    /// </summary>
    public double BiasVerticalW { get; internal set; }

    /// <summary>Measurement noise variance for the rest gyroscope bias estimation update.</summary>
    public double BiasRestW { get; internal set; }

    /// <summary>Numerator coefficients of the gyroscope measurement low-pass filter for rest detection.</summary>
    public double[] RestGyrLpB { get; private set; } = new double[3];

    /// <summary>Denominator coefficients of the gyroscope measurement low-pass filter for rest detection.</summary>
    public double[] RestGyrLpA { get; private set; } = new double[2];

    /// <summary>Numerator coefficients of the accelerometer measurement low-pass filter for rest detection.</summary>
    public double[] RestAccLpB { get; private set; } = new double[3];

    /// <summary>Denominator coefficients of the accelerometer measurement low-pass filter for rest detection.</summary>
    public double[] RestAccLpA { get; private set; } = new double[2];

    /// <summary>Gain of the first-order filter used to update the magnetic field reference and candidate.</summary>
    public double KMagRef { get; internal set; }

    /// <summary>Numerator coefficients of the low-pass filter for the current magnetic norm and dip.</summary>
    public double[] MagNormDipLpB { get; private set; } = new double[3];

    /// <summary>Denominator coefficients of the low-pass filter for the current magnetic norm and dip.</summary>
    public double[] MagNormDipLpA { get; private set; } = new double[2];

    /// <summary>
    /// Creates a deep copy of the coefficients.
    /// </summary>
    public VQFCoefficients Clone()
    {
        var copy = (VQFCoefficients)MemberwiseClone();
        copy.AccLpB = (double[])AccLpB.Clone();
        copy.AccLpA = (double[])AccLpA.Clone();
        copy.RestGyrLpB = (double[])RestGyrLpB.Clone();
        copy.RestGyrLpA = (double[])RestGyrLpA.Clone();
        copy.RestAccLpB = (double[])RestAccLpB.Clone();
        copy.RestAccLpA = (double[])RestAccLpA.Clone();
        copy.MagNormDipLpB = (double[])MagNormDipLpB.Clone();
        copy.MagNormDipLpA = (double[])MagNormDipLpA.Clone();
        return copy;
    }
}
