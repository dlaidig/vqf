// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

/// <summary>
/// Filter state of the <see cref="VQF"/> class.
/// </summary>
/// <remarks>
/// The relevant parts of the state can be accessed via methods of the <see cref="VQF"/> class, e.g.
/// <see cref="VQF.Quat6D"/>, <see cref="VQF.Quat9D"/>, <see cref="VQF.BiasEstimate"/>,
/// <see cref="VQF.SetBiasEstimate"/>, <see cref="VQF.RestDetected"/> and <see cref="VQF.MagDistDetected"/>.
/// To reset the state to the initial values, use <see cref="VQF.ResetState"/>.
/// Direct access to the full state is typically only needed for debugging purposes.
/// </remarks>
public sealed class VQFState
{
    /// <summary>Angular velocity strapdown integration quaternion.</summary>
    public double[] GyrQuat { get; private set; } = new double[4];

    /// <summary>Inclination correction quaternion.</summary>
    public double[] AccQuat { get; private set; } = new double[4];

    /// <summary>Heading difference δ between the 6D earth frame and the 9D earth frame (in rad).</summary>
    public double Delta { get; set; }

    /// <summary>True if it has been detected that the IMU is currently at rest.</summary>
    public bool RestDetected { get; set; }

    /// <summary>True if magnetic disturbances have been detected.</summary>
    public bool MagDistDetected { get; set; }

    /// <summary>Last low-pass filtered acceleration in the almost-inertial frame.</summary>
    public double[] LastAccLp { get; private set; } = new double[3];

    /// <summary>Internal low-pass filter state for <see cref="LastAccLp"/>.</summary>
    public double[] AccLpState { get; private set; } = new double[3 * 2];

    /// <summary>Last inclination correction angular rate (in rad/s).</summary>
    public double LastAccCorrAngularRate { get; set; }

    /// <summary>Gain used for heading correction to ensure fast initial convergence.</summary>
    public double KMagInit { get; set; }

    /// <summary>Last heading disagreement angle (in rad).</summary>
    public double LastMagDisAngle { get; set; }

    /// <summary>Last heading correction angular rate (in rad/s).</summary>
    public double LastMagCorrAngularRate { get; set; }

    /// <summary>Current gyroscope bias estimate (in rad/s).</summary>
    public double[] Bias { get; private set; } = new double[3];

    /// <summary>Covariance matrix of the gyroscope bias estimate (3x3, row-major, in (0.01 °/s)²).</summary>
    public double[] BiasP { get; private set; } = new double[9];

    /// <summary>
    /// Internal state of the Butterworth low-pass filter for the rotation matrix coefficients used in motion bias
    /// estimation.
    /// </summary>
    public double[] MotionBiasEstRLpState { get; private set; } = new double[9 * 2];

    /// <summary>Internal low-pass filter state for the rotated bias estimate used in motion bias estimation.</summary>
    public double[] MotionBiasEstBiasLpState { get; private set; } = new double[2 * 2];

    /// <summary>Last (squared) deviations from the reference of the last sample used in rest detection.</summary>
    public double[] RestLastSquaredDeviations { get; private set; } = new double[2];

    /// <summary>The current duration for which all sensor readings are within the rest detection thresholds.</summary>
    public double RestT { get; set; }

    /// <summary>Last low-pass filtered gyroscope measurement used as the reference for rest detection.</summary>
    public double[] RestLastGyrLp { get; private set; } = new double[3];

    /// <summary>Internal low-pass filter state for <see cref="RestLastGyrLp"/>.</summary>
    public double[] RestGyrLpState { get; private set; } = new double[3 * 2];

    /// <summary>Last low-pass filtered accelerometer measurement used as the reference for rest detection.</summary>
    public double[] RestLastAccLp { get; private set; } = new double[3];

    /// <summary>Internal low-pass filter state for <see cref="RestLastAccLp"/>.</summary>
    public double[] RestAccLpState { get; private set; } = new double[3 * 2];

    /// <summary>Norm of the currently accepted magnetic field reference.</summary>
    public double MagRefNorm { get; set; }

    /// <summary>Dip angle of the currently accepted magnetic field reference.</summary>
    public double MagRefDip { get; set; }

    /// <summary>The current duration for which the current norm and dip are close to the reference.</summary>
    public double MagUndisturbedT { get; set; }

    /// <summary>The current duration for which the magnetic field was rejected.</summary>
    public double MagRejectT { get; set; }

    /// <summary>Norm of the alternative magnetic field reference currently being evaluated.</summary>
    public double MagCandidateNorm { get; set; }

    /// <summary>Dip angle of the alternative magnetic field reference currently being evaluated.</summary>
    public double MagCandidateDip { get; set; }

    /// <summary>The current duration for which the norm and dip are close to the candidate.</summary>
    public double MagCandidateT { get; set; }

    /// <summary>Norm and dip angle of the current magnetometer measurements.</summary>
    public double[] MagNormDip { get; private set; } = new double[2];

    /// <summary>Internal low-pass filter state for the current norm and dip angle.</summary>
    public double[] MagNormDipLpState { get; private set; } = new double[2 * 2];

    /// <summary>
    /// All array-valued state elements, used for copying and validation.
    /// </summary>
    private double[][] Arrays =>
    [
        GyrQuat, AccQuat, LastAccLp, AccLpState, Bias, BiasP, MotionBiasEstRLpState, MotionBiasEstBiasLpState,
        RestLastSquaredDeviations, RestLastGyrLp, RestGyrLpState, RestLastAccLp, RestAccLpState, MagNormDip,
        MagNormDipLpState,
    ];

    /// <summary>
    /// Returns true if all arrays exist and have the expected lengths.
    /// </summary>
    internal bool HasValidLayout()
    {
        return Arrays.Zip(new VQFState().Arrays, (actual, expected) => actual.Length == expected.Length).All(valid => valid);
    }

    /// <summary>
    /// Creates a deep copy of the state.
    /// </summary>
    public VQFState Clone()
    {
        var copy = (VQFState)MemberwiseClone();
        copy.GyrQuat = (double[])GyrQuat.Clone();
        copy.AccQuat = (double[])AccQuat.Clone();
        copy.LastAccLp = (double[])LastAccLp.Clone();
        copy.AccLpState = (double[])AccLpState.Clone();
        copy.Bias = (double[])Bias.Clone();
        copy.BiasP = (double[])BiasP.Clone();
        copy.MotionBiasEstRLpState = (double[])MotionBiasEstRLpState.Clone();
        copy.MotionBiasEstBiasLpState = (double[])MotionBiasEstBiasLpState.Clone();
        copy.RestLastSquaredDeviations = (double[])RestLastSquaredDeviations.Clone();
        copy.RestLastGyrLp = (double[])RestLastGyrLp.Clone();
        copy.RestGyrLpState = (double[])RestGyrLpState.Clone();
        copy.RestLastAccLp = (double[])RestLastAccLp.Clone();
        copy.RestAccLpState = (double[])RestAccLpState.Clone();
        copy.MagNormDip = (double[])MagNormDip.Clone();
        copy.MagNormDipLpState = (double[])MagNormDipLpState.Clone();
        return copy;
    }
}
