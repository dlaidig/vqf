// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

/// <summary>
/// Estimation results for every sample, returned by <see cref="VQF.UpdateBatch"/> and <see cref="OfflineVQF"/>.
/// </summary>
public sealed class VQFBatchResult
{
    private VQFBatchResult(int n, bool hasMag)
    {
        Quat6D = new QuaternionD[n];
        Quat9D = hasMag ? new QuaternionD[n] : null;
        Delta = hasMag ? new double[n] : null;
        Bias = new Vector3D[n];
        BiasSigma = new double[n];
        RestDetected = new bool[n];
        MagDistDetected = hasMag ? new bool[n] : null;
    }

    /// <summary>6D (magnetometer-free) orientation quaternions.</summary>
    public QuaternionD[] Quat6D { get; }

    /// <summary>9D orientation quaternions, null if no magnetometer data was given.</summary>
    public QuaternionD[]? Quat9D { get; }

    /// <summary>Heading difference angles in rad, null if no magnetometer data was given.</summary>
    public double[]? Delta { get; }

    /// <summary>Gyroscope bias estimates in rad/s.</summary>
    public Vector3D[] Bias { get; }

    /// <summary>Bias estimation uncertainties (standard deviation) in rad/s.</summary>
    public double[] BiasSigma { get; }

    /// <summary>Rest detection states.</summary>
    public bool[] RestDetected { get; }

    /// <summary>Magnetic disturbance detection states, null if no magnetometer data was given.</summary>
    public bool[]? MagDistDetected { get; }

    /// <summary>
    /// Allocates the output buffers for N samples (the 9D outputs only if magnetometer data is used).
    /// </summary>
    internal static VQFBatchResult Allocate(int n, bool hasMag) => new(n, hasMag);
}
