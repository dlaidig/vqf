// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

/// <summary>
/// Argument validation helpers (using the built-in throw helpers where available).
/// </summary>
internal static class ThrowHelper
{
    public static void ThrowIfNull(object? argument, string paramName)
    {
#if NET
        ArgumentNullException.ThrowIfNull(argument, paramName);
#else
        if (argument is null)
        {
            throw new ArgumentNullException(paramName);
        }
#endif
    }

    public static void CheckLength(ReadOnlySpan<double> span, int length, string paramName)
    {
        if (span.Length < length)
        {
            throw new ArgumentException($"At least {length} elements are required.", paramName);
        }
    }

    /// <summary>
    /// Validates the inputs of the batch methods: all spans must have the same length (mag may be empty).
    /// </summary>
    public static void ValidateBatchArguments(ReadOnlySpan<Vector3D> gyr, ReadOnlySpan<Vector3D> acc,
        ReadOnlySpan<Vector3D> mag)
    {
        if (acc.Length != gyr.Length)
        {
            throw new ArgumentException("Gyroscope and accelerometer data must have the same length.", nameof(acc));
        }
        if (!mag.IsEmpty && mag.Length != gyr.Length)
        {
            throw new ArgumentException("Magnetometer data must be empty or have the same length as the gyroscope data.",
                nameof(mag));
        }
    }

    public static void ThrowIfNotPositive(double value, string paramName, string message)
    {
        // written as !(value > 0) so that NaN is rejected as well
        if (!(value > 0))
        {
            throw new ArgumentOutOfRangeException(paramName, value, message);
        }
    }
}
