// SPDX-FileCopyrightText: 2021 Daniel Laidig <laidig@control.tu-berlin.de>
// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

/// <summary>
/// A Versatile Quaternion-based Filter for IMU Orientation Estimation.
/// </summary>
/// <remarks>
/// <para>
/// This class implements the orientation estimation filter described in the following publication:
/// D. Laidig and T. Seel. "VQF: Highly Accurate IMU Orientation Estimation with Bias Estimation and Magnetic
/// Disturbance Rejection." Information Fusion 2023, 91, 187--204. doi:10.1016/j.inffus.2022.10.014.
/// [Accepted manuscript available at arXiv:2203.17024.]
/// </para>
/// <para>
/// The filter can perform simultaneous 6D (magnetometer-free) and 9D (gyr+acc+mag) sensor fusion and can also be
/// used without magnetometer data. It performs rest detection, gyroscope bias estimation during rest and motion,
/// and magnetic disturbance detection and rejection. Different sampling rates for gyroscopes, accelerometers, and
/// magnetometers are supported as well. While in most cases, the defaults will be reasonable, the algorithm can be
/// influenced via a number of tuning parameters (see <see cref="VQFParams"/>).
/// </para>
/// <para>
/// To use this class, (1) create an instance and provide the sampling time and, optionally, parameters,
/// (2) for every sample, call one of the update methods to feed the algorithm with IMU data, and (3) access the
/// estimation results with <see cref="Quat6D"/>, <see cref="Quat9D"/> and the other properties. If the full data is
/// available, <see cref="UpdateBatch"/> can be used. For offline processing, see <see cref="OfflineVQF"/>.
/// </para>
/// <para>
/// This is a pure C# port of the C++ implementation. All calculations are performed in double precision.
/// Internally (and in <see cref="VQFState"/>), quaternions are stored as [w, x, y, z] and 3x3 matrices in row-major
/// order.
/// </para>
/// </remarks>
public partial class VQF
{
    private VQFState _state;
    private readonly VQFCoefficients _coeffs;

    /// <summary>
    /// Initializes the object with default parameters.
    /// </summary>
    /// <param name="gyrTs">sampling time of the gyroscope measurements in seconds</param>
    /// <param name="accTs">sampling time of the accelerometer measurements in seconds (the value of
    /// <paramref name="gyrTs"/> is used if set to -1)</param>
    /// <param name="magTs">sampling time of the magnetometer measurements in seconds (the value of
    /// <paramref name="gyrTs"/> is used if set to -1)</param>
    public VQF(double gyrTs, double accTs = -1.0, double magTs = -1.0)
        : this(new VQFParams(), gyrTs, accTs, magTs)
    {
    }

    /// <summary>
    /// Initializes the object with custom parameters.
    /// </summary>
    /// <example>
    /// <code>
    /// var vqf = new VQF(new VQFParams { MagDistRejectionEnabled = false }, 0.01); // 100 Hz
    /// </code>
    /// To use this class as a replacement for the basic version BasicVQF, pass the following parameters:
    /// <code>
    /// var vqf = new VQF(new VQFParams
    /// {
    ///     MotionBiasEstEnabled = false,
    ///     RestBiasEstEnabled = false,
    ///     MagDistRejectionEnabled = false,
    /// }, 0.01);
    /// </code>
    /// </example>
    /// <param name="parameters">parameters to use</param>
    /// <param name="gyrTs">sampling time of the gyroscope measurements in seconds</param>
    /// <param name="accTs">sampling time of the accelerometer measurements in seconds (the value of
    /// <paramref name="gyrTs"/> is used if set to -1)</param>
    /// <param name="magTs">sampling time of the magnetometer measurements in seconds (the value of
    /// <paramref name="gyrTs"/> is used if set to -1)</param>
    public VQF(VQFParams parameters, double gyrTs, double accTs = -1.0, double magTs = -1.0)
    {
        ThrowHelper.ThrowIfNull(parameters, nameof(parameters));
        ThrowHelper.ThrowIfNotPositive(gyrTs, nameof(gyrTs), "Sampling time must be positive.");

        Params = parameters;
        _state = new VQFState();
        _coeffs = new VQFCoefficients
        {
            GyrTs = gyrTs,
            AccTs = accTs > 0 ? accTs : gyrTs,
            MagTs = magTs > 0 ? magTs : gyrTs,
        };

        Setup();
    }

    /// <summary>
    /// Performs gyroscope update step.
    /// </summary>
    /// <remarks>
    /// It is only necessary to call this method directly if gyroscope, accelerometers and magnetometers have
    /// different sampling rates. Otherwise, simply use <see cref="Update(Vector3D, Vector3D)"/>.
    /// </remarks>
    /// <param name="gyr">gyroscope measurement in rad/s</param>
    public void UpdateGyr(Vector3D gyr)
    {
        Span<double> buffer = stackalloc double[] { gyr.X, gyr.Y, gyr.Z };
        UpdateGyr(buffer);
    }

    /// <summary>
    /// Performs accelerometer update step.
    /// </summary>
    /// <remarks>
    /// It is only necessary to call this method directly if gyroscope, accelerometers and magnetometers have
    /// different sampling rates. Otherwise, simply use <see cref="Update(Vector3D, Vector3D)"/>.
    /// Should be called after <see cref="UpdateGyr(Vector3D)"/> and before <see cref="UpdateMag(Vector3D)"/>.
    /// </remarks>
    /// <param name="acc">accelerometer measurement in m/s²</param>
    public void UpdateAcc(Vector3D acc)
    {
        Span<double> buffer = stackalloc double[] { acc.X, acc.Y, acc.Z };
        UpdateAcc(buffer);
    }

    /// <summary>
    /// Performs magnetometer update step.
    /// </summary>
    /// <remarks>
    /// It is only necessary to call this method directly if gyroscope, accelerometers and magnetometers have
    /// different sampling rates. Otherwise, simply use <see cref="Update(Vector3D, Vector3D, Vector3D)"/>.
    /// Should be called after <see cref="UpdateAcc(Vector3D)"/>.
    /// </remarks>
    /// <param name="mag">magnetometer measurement in arbitrary units</param>
    public void UpdateMag(Vector3D mag)
    {
        Span<double> buffer = stackalloc double[] { mag.X, mag.Y, mag.Z };
        UpdateMag(buffer);
    }

    /// <summary>
    /// Performs filter update step for one sample (magnetometer-free).
    /// </summary>
    /// <param name="gyr">gyroscope measurement in rad/s</param>
    /// <param name="acc">accelerometer measurement in m/s²</param>
    public void Update(Vector3D gyr, Vector3D acc)
    {
        UpdateGyr(gyr);
        UpdateAcc(acc);
    }

    /// <summary>
    /// Performs filter update step for one sample (with magnetometer measurement).
    /// </summary>
    /// <param name="gyr">gyroscope measurement in rad/s</param>
    /// <param name="acc">accelerometer measurement in m/s²</param>
    /// <param name="mag">magnetometer measurement in arbitrary units</param>
    public void Update(Vector3D gyr, Vector3D acc, Vector3D mag)
    {
        UpdateGyr(gyr);
        UpdateAcc(acc);
        UpdateMag(mag);
    }

    /// <summary>
    /// Performs batch update for multiple samples at once.
    /// </summary>
    /// <remarks>
    /// All data must have the same sampling rate. If <paramref name="mag"/> is empty, the magnetometer update is
    /// skipped and the 9D outputs (<see cref="VQFBatchResult.Quat9D"/>, <see cref="VQFBatchResult.Delta"/>,
    /// <see cref="VQFBatchResult.MagDistDetected"/>) are null.
    /// </remarks>
    /// <param name="gyr">gyroscope measurements in rad/s</param>
    /// <param name="acc">accelerometer measurements in m/s² (same length as <paramref name="gyr"/>)</param>
    /// <param name="mag">magnetometer measurements in arbitrary units (same length as <paramref name="gyr"/> or
    /// empty)</param>
    /// <returns>the estimation results for every sample</returns>
    public VQFBatchResult UpdateBatch(ReadOnlySpan<Vector3D> gyr, ReadOnlySpan<Vector3D> acc,
        ReadOnlySpan<Vector3D> mag = default)
    {
        ThrowHelper.ValidateBatchArguments(gyr, acc, mag);
        bool hasMag = !mag.IsEmpty;
        var result = VQFBatchResult.Allocate(gyr.Length, hasMag);
        for (int i = 0; i < gyr.Length; i++)
        {
            if (hasMag)
            {
                Update(gyr[i], acc[i], mag[i]);
                result.Quat9D![i] = Quat9D;
                result.Delta![i] = _state.Delta;
                result.MagDistDetected![i] = _state.MagDistDetected;
            }
            else
            {
                Update(gyr[i], acc[i]);
            }
            result.Quat6D[i] = Quat6D;
            result.Bias[i] = BiasEstimate;
            result.BiasSigma[i] = BiasSigma;
            result.RestDetected[i] = _state.RestDetected;
        }
        return result;
    }

    /// <summary>
    /// Performs gyroscope update step.
    /// </summary>
    /// <remarks>
    /// It is only necessary to call this method directly if gyroscope, accelerometers and magnetometers have
    /// different sampling rates. Otherwise, simply use <see cref="Update(Vector3D, Vector3D)"/>.
    /// </remarks>
    /// <param name="gyr">gyroscope measurement in rad/s (3 elements)</param>
    internal void UpdateGyr(ReadOnlySpan<double> gyr)
    {
        ThrowHelper.CheckLength(gyr, 3, nameof(gyr));

        // rest detection
        if (Params.RestBiasEstEnabled || Params.MagDistRejectionEnabled)
        {
            FilterVec(gyr.Slice(0, 3), Params.RestFilterTau, _coeffs.GyrTs, _coeffs.RestGyrLpB, _coeffs.RestGyrLpA,
                _state.RestGyrLpState, _state.RestLastGyrLp);

            _state.RestLastSquaredDeviations[0] = Square(gyr[0] - _state.RestLastGyrLp[0])
                + Square(gyr[1] - _state.RestLastGyrLp[1]) + Square(gyr[2] - _state.RestLastGyrLp[2]);

            double biasClip = Params.BiasClip * (Pi / 180.0);
            if (_state.RestLastSquaredDeviations[0] >= Square(Params.RestThGyr * (Pi / 180.0))
                || Math.Abs(_state.RestLastGyrLp[0]) > biasClip || Math.Abs(_state.RestLastGyrLp[1]) > biasClip
                || Math.Abs(_state.RestLastGyrLp[2]) > biasClip)
            {
                _state.RestT = 0.0;
                _state.RestDetected = false;
            }
        }

        // remove estimated gyro bias
        Span<double> gyrNoBias = stackalloc double[3];
        gyrNoBias[0] = gyr[0] - _state.Bias[0];
        gyrNoBias[1] = gyr[1] - _state.Bias[1];
        gyrNoBias[2] = gyr[2] - _state.Bias[2];

        // gyroscope prediction step
        GyrStep(_state.GyrQuat, gyrNoBias, _coeffs.GyrTs);
    }

    /// <summary>
    /// Performs accelerometer update step.
    /// </summary>
    /// <remarks>
    /// It is only necessary to call this method directly if gyroscope, accelerometers and magnetometers have
    /// different sampling rates. Otherwise, simply use <see cref="Update(Vector3D, Vector3D)"/>.
    /// Should be called after <see cref="UpdateGyr(Vector3D)"/> and before <see cref="UpdateMag(Vector3D)"/>.
    /// </remarks>
    /// <param name="acc">accelerometer measurement in m/s² (3 elements)</param>
    internal void UpdateAcc(ReadOnlySpan<double> acc)
    {
        ThrowHelper.CheckLength(acc, 3, nameof(acc));

        // ignore [0 0 0] samples
        if (acc[0] == 0.0 && acc[1] == 0.0 && acc[2] == 0.0)
        {
            return;
        }

        // rest detection
        if (Params.RestBiasEstEnabled)
        {
            FilterVec(acc.Slice(0, 3), Params.RestFilterTau, _coeffs.AccTs, _coeffs.RestAccLpB, _coeffs.RestAccLpA,
                _state.RestAccLpState, _state.RestLastAccLp);

            _state.RestLastSquaredDeviations[1] = Square(acc[0] - _state.RestLastAccLp[0])
                + Square(acc[1] - _state.RestLastAccLp[1]) + Square(acc[2] - _state.RestLastAccLp[2]);

            if (_state.RestLastSquaredDeviations[1] >= Square(Params.RestThAcc))
            {
                _state.RestT = 0.0;
                _state.RestDetected = false;
            }
            else
            {
                _state.RestT += _coeffs.AccTs;
                if (_state.RestT >= Params.RestMinT)
                {
                    _state.RestDetected = true;
                }
            }
        }

        Span<double> accEarth = stackalloc double[3];

        // filter acc in inertial frame
        QuatRotate(_state.GyrQuat, acc, accEarth);
        FilterVec(accEarth, Params.TauAcc, _coeffs.AccTs, _coeffs.AccLpB, _coeffs.AccLpA, _state.AccLpState,
            _state.LastAccLp);

        // transform to 6D earth frame, normalize and perform inclination correction
        InclinationCorrection(_state.AccQuat, _state.LastAccLp, accEarth);

        // calculate correction angular rate to facilitate debugging
        _state.LastAccCorrAngularRate = Math.Acos(accEarth[2]) / _coeffs.AccTs;

        // bias estimation
        if (Params.MotionBiasEstEnabled || Params.RestBiasEstEnabled)
        {
            double biasClip = Params.BiasClip * (Pi / 180.0);
            double[] bias = _state.Bias;
            double[] biasP = _state.BiasP;

            Span<double> accGyrQuat = stackalloc double[4];
            Span<double> r = stackalloc double[9];
            Span<double> biasLp = stackalloc double[2];

            // get rotation matrix corresponding to accGyrQuat
            GetQuat6D(accGyrQuat);
            r[0] = 1 - 2 * Square(accGyrQuat[2]) - 2 * Square(accGyrQuat[3]); // r11
            r[1] = 2 * (accGyrQuat[2] * accGyrQuat[1] - accGyrQuat[0] * accGyrQuat[3]); // r12
            r[2] = 2 * (accGyrQuat[0] * accGyrQuat[2] + accGyrQuat[3] * accGyrQuat[1]); // r13
            r[3] = 2 * (accGyrQuat[0] * accGyrQuat[3] + accGyrQuat[2] * accGyrQuat[1]); // r21
            r[4] = 1 - 2 * Square(accGyrQuat[1]) - 2 * Square(accGyrQuat[3]); // r22
            r[5] = 2 * (accGyrQuat[2] * accGyrQuat[3] - accGyrQuat[1] * accGyrQuat[0]); // r23
            r[6] = 2 * (accGyrQuat[3] * accGyrQuat[1] - accGyrQuat[0] * accGyrQuat[2]); // r31
            r[7] = 2 * (accGyrQuat[0] * accGyrQuat[1] + accGyrQuat[3] * accGyrQuat[2]); // r32
            r[8] = 1 - 2 * Square(accGyrQuat[1]) - 2 * Square(accGyrQuat[2]); // r33

            // calculate R*b_hat (only the x and y component, as z is not needed)
            biasLp[0] = r[0] * bias[0] + r[1] * bias[1] + r[2] * bias[2];
            biasLp[1] = r[3] * bias[0] + r[4] * bias[1] + r[5] * bias[2];

            // low-pass filter R and R*b_hat
            FilterVec(r, Params.TauAcc, _coeffs.AccTs, _coeffs.AccLpB, _coeffs.AccLpA, _state.MotionBiasEstRLpState,
                r);
            FilterVec(biasLp, Params.TauAcc, _coeffs.AccTs, _coeffs.AccLpB, _coeffs.AccLpA,
                _state.MotionBiasEstBiasLpState, biasLp);

            // set measurement error and covariance for the respective Kalman filter update
            Span<double> w = stackalloc double[3];
            Span<double> e = stackalloc double[3];
            if (_state.RestDetected && Params.RestBiasEstEnabled)
            {
                e[0] = _state.RestLastGyrLp[0] - bias[0];
                e[1] = _state.RestLastGyrLp[1] - bias[1];
                e[2] = _state.RestLastGyrLp[2] - bias[2];
                Matrix3SetToScaledIdentity(1.0, r);
                w.Fill(_coeffs.BiasRestW);
            }
            else if (Params.MotionBiasEstEnabled)
            {
                e[0] = -accEarth[1] / _coeffs.AccTs + biasLp[0] - r[0] * bias[0] - r[1] * bias[1] - r[2] * bias[2];
                e[1] = accEarth[0] / _coeffs.AccTs + biasLp[1] - r[3] * bias[0] - r[4] * bias[1] - r[5] * bias[2];
                e[2] = -r[6] * bias[0] - r[7] * bias[1] - r[8] * bias[2];
                w[0] = _coeffs.BiasMotionW;
                w[1] = _coeffs.BiasMotionW;
                w[2] = _coeffs.BiasVerticalW;
            }
            else
            {
                w.Fill(-1); // disable update
            }

            // Kalman filter update
            // step 1: P = P + V (also increase covariance if there is no measurement update!)
            if (biasP[0] < _coeffs.BiasP0)
            {
                biasP[0] += _coeffs.BiasV;
            }
            if (biasP[4] < _coeffs.BiasP0)
            {
                biasP[4] += _coeffs.BiasV;
            }
            if (biasP[8] < _coeffs.BiasP0)
            {
                biasP[8] += _coeffs.BiasV;
            }
            if (w[0] >= 0)
            {
                // clip disagreement to -2..2 °/s
                // (this also effectively limits the harm done by the first inclination correction step)
                Clip(e, -biasClip, biasClip);

                // step 2: K = P R^T inv(W + R P R^T)
                Span<double> k = stackalloc double[9];
                Matrix3MultiplyTpsSecond(biasP, r, k); // K = P R^T
                Matrix3Multiply(r, k, k); // K = R P R^T
                k[0] += w[0];
                k[4] += w[1];
                k[8] += w[2]; // K = W + R P R^T
                Matrix3Inv(k, k); // K = inv(W + R P R^T)
                Matrix3MultiplyTpsFirst(r, k, k); // K = R^T inv(W + R P R^T)
                Matrix3Multiply(biasP, k, k); // K = P R^T inv(W + R P R^T)

                // step 3: bias = bias + K (y - R bias) = bias + K e
                bias[0] += k[0] * e[0] + k[1] * e[1] + k[2] * e[2];
                bias[1] += k[3] * e[0] + k[4] * e[1] + k[5] * e[2];
                bias[2] += k[6] * e[0] + k[7] * e[1] + k[8] * e[2];

                // step 4: P = P - K R P
                Matrix3Multiply(k, r, k); // K = K R
                Matrix3Multiply(k, biasP, k); // K = K R P
                for (int i = 0; i < 9; i++)
                {
                    biasP[i] -= k[i];
                }

                // clip bias estimate to -2..2 °/s
                Clip(bias, -biasClip, biasClip);
            }
        }
    }

    /// <summary>
    /// Performs magnetometer update step.
    /// </summary>
    /// <remarks>
    /// It is only necessary to call this method directly if gyroscope, accelerometers and magnetometers have
    /// different sampling rates. Otherwise, simply use
    /// <see cref="Update(Vector3D, Vector3D, Vector3D)"/>.
    /// Should be called after <see cref="UpdateAcc(Vector3D)"/>.
    /// </remarks>
    /// <param name="mag">magnetometer measurement in arbitrary units (3 elements)</param>
    internal void UpdateMag(ReadOnlySpan<double> mag)
    {
        ThrowHelper.CheckLength(mag, 3, nameof(mag));

        // ignore [0 0 0] samples
        if (mag[0] == 0.0 && mag[1] == 0.0 && mag[2] == 0.0)
        {
            return;
        }

        Span<double> magEarth = stackalloc double[3];

        // bring magnetometer measurement into 6D earth frame
        Span<double> accGyrQuat = stackalloc double[4];
        GetQuat6D(accGyrQuat);
        QuatRotate(accGyrQuat, mag, magEarth);

        if (Params.MagDistRejectionEnabled)
        {
            double[] magNormDip = _state.MagNormDip;
            magNormDip[0] = Norm(magEarth);
            magNormDip[1] = -Math.Asin(magEarth[2] / magNormDip[0]);

            if (Params.MagCurrentTau > 0)
            {
                FilterVec(magNormDip, Params.MagCurrentTau, _coeffs.MagTs, _coeffs.MagNormDipLpB,
                    _coeffs.MagNormDipLpA, _state.MagNormDipLpState, magNormDip);
            }

            // magnetic disturbance detection
            if (Math.Abs(magNormDip[0] - _state.MagRefNorm) < Params.MagNormTh * _state.MagRefNorm
                && Math.Abs(magNormDip[1] - _state.MagRefDip) < Params.MagDipTh * (Pi / 180.0))
            {
                _state.MagUndisturbedT += _coeffs.MagTs;
                if (_state.MagUndisturbedT >= Params.MagMinUndisturbedTime)
                {
                    _state.MagDistDetected = false;
                    _state.MagRefNorm += _coeffs.KMagRef * (magNormDip[0] - _state.MagRefNorm);
                    _state.MagRefDip += _coeffs.KMagRef * (magNormDip[1] - _state.MagRefDip);
                }
            }
            else
            {
                _state.MagUndisturbedT = 0.0;
                _state.MagDistDetected = true;
            }

            // new magnetic field acceptance
            if (Math.Abs(magNormDip[0] - _state.MagCandidateNorm) < Params.MagNormTh * _state.MagCandidateNorm
                && Math.Abs(magNormDip[1] - _state.MagCandidateDip) < Params.MagDipTh * (Pi / 180.0))
            {
                if (Norm(_state.RestLastGyrLp) >= Params.MagNewMinGyr * (Pi / 180.0))
                {
                    _state.MagCandidateT += _coeffs.MagTs;
                }
                _state.MagCandidateNorm += _coeffs.KMagRef * (magNormDip[0] - _state.MagCandidateNorm);
                _state.MagCandidateDip += _coeffs.KMagRef * (magNormDip[1] - _state.MagCandidateDip);

                if (_state.MagDistDetected && (_state.MagCandidateT >= Params.MagNewTime || (
                        _state.MagRefNorm == 0.0 && _state.MagCandidateT >= Params.MagNewFirstTime)))
                {
                    _state.MagRefNorm = _state.MagCandidateNorm;
                    _state.MagRefDip = _state.MagCandidateDip;
                    _state.MagDistDetected = false;
                    _state.MagUndisturbedT = Params.MagMinUndisturbedTime;
                }
            }
            else
            {
                _state.MagCandidateT = 0.0;
                _state.MagCandidateNorm = magNormDip[0];
                _state.MagCandidateDip = magNormDip[1];
            }
        }

        // calculate disagreement angle based on current magnetometer measurement
        _state.LastMagDisAngle = Math.Atan2(magEarth[0], magEarth[1]) - _state.Delta;

        // make sure the disagreement angle is in the range [-pi, pi]
        _state.LastMagDisAngle = WrapToPi(_state.LastMagDisAngle);

        // magnetic disturbance rejection and fast initial convergence
        double magRejectT = _state.MagRejectT;
        double kMagInit = _state.KMagInit;
        double k = HeadingCorrectionGain(_coeffs.KMag, _state.MagDistDetected, _coeffs.MagTs, Params,
            ref magRejectT, ref kMagInit);
        _state.MagRejectT = magRejectT;
        _state.KMagInit = kMagInit;

        // first-order filter step
        _state.Delta += k * _state.LastMagDisAngle;
        // calculate correction angular rate to facilitate debugging
        _state.LastMagCorrAngularRate = k * _state.LastMagDisAngle / _coeffs.MagTs;

        // make sure delta is in the range [-pi, pi]
        _state.Delta = WrapToPi(_state.Delta);
    }

    /// <summary>
    /// Performs filter update step for one sample (magnetometer-free).
    /// </summary>
    /// <param name="gyr">gyroscope measurement in rad/s (3 elements)</param>
    /// <param name="acc">accelerometer measurement in m/s² (3 elements)</param>
    internal void Update(ReadOnlySpan<double> gyr, ReadOnlySpan<double> acc)
    {
        UpdateGyr(gyr);
        UpdateAcc(acc);
    }

    /// <summary>
    /// Performs filter update step for one sample (with magnetometer measurement).
    /// </summary>
    /// <param name="gyr">gyroscope measurement in rad/s (3 elements)</param>
    /// <param name="acc">accelerometer measurement in m/s² (3 elements)</param>
    /// <param name="mag">magnetometer measurement in arbitrary units (3 elements)</param>
    internal void Update(ReadOnlySpan<double> gyr, ReadOnlySpan<double> acc, ReadOnlySpan<double> mag)
    {
        UpdateGyr(gyr);
        UpdateAcc(acc);
        UpdateMag(mag);
    }

    /// <summary>
    /// Angular velocity strapdown integration quaternion.
    /// </summary>
    public QuaternionD Quat3D => QuaternionD.FromSpan(_state.GyrQuat);

    /// <summary>
    /// 6D (magnetometer-free) orientation quaternion.
    /// </summary>
    public QuaternionD Quat6D
    {
        get
        {
            Span<double> quat = stackalloc double[4];
            GetQuat6D(quat);
            return QuaternionD.FromSpan(quat);
        }
    }

    /// <summary>
    /// 9D (with magnetometers) orientation quaternion.
    /// </summary>
    public QuaternionD Quat9D
    {
        get
        {
            Span<double> quat = stackalloc double[4];
            GetQuat6D(quat);
            QuatApplyDelta(quat, _state.Delta, quat);
            return QuaternionD.FromSpan(quat);
        }
    }

    /// <summary>
    /// Heading difference δ (in rad) between the 6D earth frame and the 9D earth frame.
    /// </summary>
    /// <remarks>
    /// The corresponding quaternion is [cos(δ/2), 0, 0, sin(δ/2)].
    /// </remarks>
    public double Delta => _state.Delta;

    /// <summary>
    /// Current gyroscope bias estimate (in rad/s).
    /// </summary>
    public Vector3D BiasEstimate => Vector3D.FromSpan(_state.Bias);

    /// <summary>
    /// Standard deviation sigma of the gyroscope bias estimation uncertainty (in rad/s).
    /// </summary>
    /// <remarks>
    /// The standard deviation represents the estimation uncertainty in the worst direction and is based on an upper
    /// bound of the largest eigenvalue of the covariance matrix.
    /// </remarks>
    public double BiasSigma
    {
        get
        {
            // use largest absolute row sum as upper bound estimate for largest eigenvalue (Gershgorin circle theorem)
            // and clip output to biasSigmaInit
            double p = Math.Min(MaxAbsRowSum(_state.BiasP), _coeffs.BiasP0);
            // convert standard deviation from 0.01deg to rad
            return Math.Sqrt(p) * (Pi / 100.0 / 180.0);
        }
    }

    /// <summary>
    /// Sets the current gyroscope bias estimate and the uncertainty.
    /// </summary>
    /// <remarks>
    /// If a value for the uncertainty sigma is given, the covariance matrix is set to a corresponding scaled
    /// identity matrix.
    /// </remarks>
    /// <param name="bias">gyroscope bias estimate in rad/s</param>
    /// <param name="sigma">standard deviation of the estimation uncertainty (rad/s) - set to -1 (default) in
    /// order to not change the estimation covariance matrix</param>
    public void SetBiasEstimate(Vector3D bias, double sigma = -1.0)
    {
        bias.CopyTo(_state.Bias);
        if (sigma > 0)
        {
            double p = Square(sigma * (180.0 * 100.0 / Pi));
            Matrix3SetToScaledIdentity(p, _state.BiasP);
        }
    }

    /// <summary>
    /// True if rest was detected.
    /// </summary>
    public bool RestDetected => _state.RestDetected;

    /// <summary>
    /// True if a disturbed magnetic field was detected.
    /// </summary>
    public bool MagDistDetected => _state.MagDistDetected;

    /// <summary>
    /// Relative deviations used in rest detection.
    /// </summary>
    /// <remarks>
    /// Looking at those values can be useful to understand how rest detection is working and which thresholds are
    /// suitable. The values are the last deviations for gyroscope and accelerometer, relative to the threshold.
    /// In order for rest to be detected, both values must stay below 1.
    /// </remarks>
    public (double Gyr, double Acc) RelativeRestDeviations =>
        (Math.Sqrt(_state.RestLastSquaredDeviations[0]) / (Params.RestThGyr * (Pi / 180.0)),
         Math.Sqrt(_state.RestLastSquaredDeviations[1]) / Params.RestThAcc);

    /// <summary>
    /// Norm of the currently accepted magnetic field reference.
    /// </summary>
    public double MagRefNorm => _state.MagRefNorm;

    /// <summary>
    /// Dip angle of the currently accepted magnetic field reference.
    /// </summary>
    public double MagRefDip => _state.MagRefDip;

    /// <summary>
    /// Overwrites the current magnetic field reference.
    /// </summary>
    /// <param name="norm">norm of the magnetic field reference</param>
    /// <param name="dip">dip angle of the magnetic field reference</param>
    public void SetMagRef(double norm, double dip)
    {
        _state.MagRefNorm = norm;
        _state.MagRefDip = dip;
    }

    /// <summary>
    /// Sets the time constant for accelerometer low-pass filtering.
    /// </summary>
    /// <remarks>For more details, see <see cref="VQFParams.TauAcc"/>.</remarks>
    /// <param name="tauAcc">time constant τ_acc in seconds</param>
    public void SetTauAcc(double tauAcc)
    {
        // exact comparison as in the C++ implementation: only an unchanged value skips the coefficient update
        // ReSharper disable once CompareOfFloatsByEqualityOperator
        if (Params.TauAcc == tauAcc)
        {
            return;
        }
        double[] newB = new double[3];
        double[] newA = new double[2];

        // calculate (and validate) the new coefficients before changing anything
        FilterCoeffs(tauAcc, _coeffs.AccTs, newB, newA);
        Params = Params with { TauAcc = tauAcc };
        FilterAdaptStateForCoeffChange(_state.LastAccLp, _coeffs.AccLpB, _coeffs.AccLpA, newB, newA,
            _state.AccLpState);

        // For R and biasLP, the last value is not saved in the state.
        // Since b0 is small (at reasonable settings), the last output is close to state[0].
        Span<double> r = stackalloc double[9];
        for (int i = 0; i < 9; i++)
        {
            r[i] = _state.MotionBiasEstRLpState[2 * i];
        }
        FilterAdaptStateForCoeffChange(r, _coeffs.AccLpB, _coeffs.AccLpA, newB, newA,
            _state.MotionBiasEstRLpState);
        Span<double> biasLp = stackalloc double[2];
        for (int i = 0; i < 2; i++)
        {
            biasLp[i] = _state.MotionBiasEstBiasLpState[2 * i];
        }
        FilterAdaptStateForCoeffChange(biasLp, _coeffs.AccLpB, _coeffs.AccLpA, newB, newA,
            _state.MotionBiasEstBiasLpState);

        newB.AsSpan().CopyTo(_coeffs.AccLpB);
        newA.AsSpan().CopyTo(_coeffs.AccLpA);
    }

    /// <summary>
    /// Sets the time constant for the magnetometer update.
    /// </summary>
    /// <remarks>For more details, see <see cref="VQFParams.TauMag"/>.</remarks>
    /// <param name="tauMag">time constant τ_mag in seconds</param>
    public void SetTauMag(double tauMag)
    {
        Params = Params with { TauMag = tauMag };
        _coeffs.KMag = GainFromTau(Params.TauMag, _coeffs.MagTs);
    }

    /// <summary>
    /// Enables/disables gyroscope bias estimation during motion.
    /// </summary>
    public void SetMotionBiasEstEnabled(bool enabled)
    {
        if (Params.MotionBiasEstEnabled == enabled)
        {
            return;
        }
        Params = Params with { MotionBiasEstEnabled = enabled };
        _state.MotionBiasEstRLpState.AsSpan().Fill(double.NaN);
        _state.MotionBiasEstBiasLpState.AsSpan().Fill(double.NaN);
    }

    /// <summary>
    /// Enables/disables rest detection and bias estimation during rest.
    /// </summary>
    public void SetRestBiasEstEnabled(bool enabled)
    {
        if (Params.RestBiasEstEnabled == enabled)
        {
            return;
        }
        Params = Params with { RestBiasEstEnabled = enabled };
        _state.RestDetected = false;
        _state.RestLastSquaredDeviations.AsSpan().Clear();
        _state.RestT = 0.0;
        _state.RestLastGyrLp.AsSpan().Clear();
        _state.RestGyrLpState.AsSpan().Fill(double.NaN);
        _state.RestLastAccLp.AsSpan().Clear();
        _state.RestAccLpState.AsSpan().Fill(double.NaN);
    }

    /// <summary>
    /// Enables/disables magnetic disturbance detection and rejection.
    /// </summary>
    public void SetMagDistRejectionEnabled(bool enabled)
    {
        if (Params.MagDistRejectionEnabled == enabled)
        {
            return;
        }
        Params = Params with { MagDistRejectionEnabled = enabled };
        _state.MagDistDetected = true;
        _state.MagRefNorm = 0.0;
        _state.MagRefDip = 0.0;
        _state.MagUndisturbedT = 0.0;
        _state.MagRejectT = Params.MagMaxRejectionTime;
        _state.MagCandidateNorm = -1.0;
        _state.MagCandidateDip = 0.0;
        _state.MagCandidateT = 0.0;
        _state.MagNormDipLpState.AsSpan().Fill(double.NaN);
    }

    /// <summary>
    /// Sets the current thresholds for rest detection.
    /// </summary>
    /// <remarks>
    /// For details about the parameters, see <see cref="VQFParams.RestThGyr"/> and <see cref="VQFParams.RestThAcc"/>.
    /// </remarks>
    public void SetRestDetectionThresholds(double thGyr, double thAcc)
    {
        Params = Params with { RestThGyr = thGyr, RestThAcc = thAcc };
    }

    /// <summary>
    /// Current parameters (immutable; use the setter methods such as <see cref="SetTauAcc"/> to change them).
    /// </summary>
    public VQFParams Params { get; private set; }

    /// <summary>
    /// Returns a copy of the coefficients used by the algorithm.
    /// </summary>
    public VQFCoefficients GetCoefficients() => _coeffs.Clone();

    /// <summary>
    /// Returns a copy of the current state.
    /// </summary>
    public VQFState GetState() => _state.Clone();

    /// <summary>
    /// Overwrites the current state.
    /// </summary>
    /// <remarks>
    /// This method allows to set a completely arbitrary filter state and is intended for debugging purposes. In
    /// combination with <see cref="GetState"/>, individual elements of the state can be modified.
    /// </remarks>
    /// <param name="state">the new state (a copy is stored)</param>
    public void SetState(VQFState state)
    {
        ThrowHelper.ThrowIfNull(state, nameof(state));
        if (!state.HasValidLayout())
        {
            throw new ArgumentException("State arrays have invalid lengths.", nameof(state));
        }
        _state = state.Clone();
    }

    /// <summary>
    /// Resets the state to the default values at initialization.
    /// </summary>
    /// <remarks>
    /// Resetting the state is equivalent to creating a new instance of this class.
    /// </remarks>
    public void ResetState()
    {
        QuatSetToIdentity(_state.GyrQuat);
        QuatSetToIdentity(_state.AccQuat);
        _state.Delta = 0.0;

        _state.RestDetected = false;
        _state.MagDistDetected = true;

        _state.LastAccLp.AsSpan().Clear();
        _state.AccLpState.AsSpan().Fill(double.NaN);
        _state.LastAccCorrAngularRate = 0.0;

        _state.KMagInit = 1.0;
        _state.LastMagDisAngle = 0.0;
        _state.LastMagCorrAngularRate = 0.0;

        _state.Bias.AsSpan().Clear();
        Matrix3SetToScaledIdentity(_coeffs.BiasP0, _state.BiasP);

        _state.MotionBiasEstRLpState.AsSpan().Fill(double.NaN);
        _state.MotionBiasEstBiasLpState.AsSpan().Fill(double.NaN);

        _state.RestLastSquaredDeviations.AsSpan().Clear();
        _state.RestT = 0.0;
        _state.RestLastGyrLp.AsSpan().Clear();
        _state.RestGyrLpState.AsSpan().Fill(double.NaN);
        _state.RestLastAccLp.AsSpan().Clear();
        _state.RestAccLpState.AsSpan().Fill(double.NaN);

        _state.MagRefNorm = 0.0;
        _state.MagRefDip = 0.0;
        _state.MagUndisturbedT = 0.0;
        _state.MagRejectT = Params.MagMaxRejectionTime;
        _state.MagCandidateNorm = -1.0;
        _state.MagCandidateDip = 0.0;
        _state.MagCandidateT = 0.0;
        _state.MagNormDip.AsSpan().Clear();
        _state.MagNormDipLpState.AsSpan().Fill(double.NaN);
    }

    /// <summary>
    /// Calculates coefficients based on parameters and sampling rates.
    /// </summary>
    private void Setup()
    {
        FilterCoeffs(Params.TauAcc, _coeffs.AccTs, _coeffs.AccLpB, _coeffs.AccLpA);

        _coeffs.KMag = GainFromTau(Params.TauMag, _coeffs.MagTs);

        _coeffs.BiasP0 = Square(Params.BiasSigmaInit * 100.0);
        // the system noise increases the variance from 0 to (0.1 °/s)^2 in biasForgettingTime seconds
        _coeffs.BiasV = Square(0.1 * 100.0) * _coeffs.AccTs / Params.BiasForgettingTime;

        double pMotion = Square(Params.BiasSigmaMotion * 100.0);
        _coeffs.BiasMotionW = Square(pMotion) / _coeffs.BiasV + pMotion;
        _coeffs.BiasVerticalW = _coeffs.BiasMotionW / Math.Max(Params.BiasVerticalForgettingFactor, 1e-10);

        double pRest = Square(Params.BiasSigmaRest * 100.0);
        _coeffs.BiasRestW = Square(pRest) / _coeffs.BiasV + pRest;

        FilterCoeffs(Params.RestFilterTau, _coeffs.GyrTs, _coeffs.RestGyrLpB, _coeffs.RestGyrLpA);
        FilterCoeffs(Params.RestFilterTau, _coeffs.AccTs, _coeffs.RestAccLpB, _coeffs.RestAccLpA);

        _coeffs.KMagRef = GainFromTau(Params.MagRefTau, _coeffs.MagTs);
        if (Params.MagCurrentTau > 0)
        {
            FilterCoeffs(Params.MagCurrentTau, _coeffs.MagTs, _coeffs.MagNormDipLpB, _coeffs.MagNormDipLpA);
        }
        else
        {
            _coeffs.MagNormDipLpB.AsSpan().Fill(double.NaN);
            _coeffs.MagNormDipLpA.AsSpan().Fill(double.NaN);
        }

        ResetState();
    }

    private void GetQuat6D(Span<double> output) => QuatMultiply(_state.AccQuat, _state.GyrQuat, output);

    /// <summary>
    /// Gives direct (non-copying) access to the current state for internal use, e.g. by <see cref="OfflineVQF"/>.
    /// </summary>
    internal VQFState StateReference => _state;
}
