// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

/// <summary>
/// A three-dimensional vector in double precision, e.g. a gyroscope, accelerometer or magnetometer measurement.
/// </summary>
/// <param name="X">x component</param>
/// <param name="Y">y component</param>
/// <param name="Z">z component</param>
public readonly record struct Vector3D(double X, double Y, double Z)
{
    /// <summary>The zero vector.</summary>
    public static Vector3D Zero => default;

    /// <summary>Euclidean norm of the vector.</summary>
    public double Norm => Math.Sqrt((X * X) + (Y * Y) + (Z * Z));

    /// <summary>
    /// Creates a vector from the first three elements of a span.
    /// </summary>
    public static Vector3D FromSpan(ReadOnlySpan<double> values)
    {
        ThrowHelper.CheckLength(values, 3, nameof(values));
        return new Vector3D(values[0], values[1], values[2]);
    }

    /// <summary>
    /// Copies the components [x, y, z] into a span.
    /// </summary>
    public void CopyTo(Span<double> destination)
    {
        ThrowHelper.CheckLength(destination, 3, nameof(destination));
        destination[0] = X;
        destination[1] = Y;
        destination[2] = Z;
    }

    /// <summary>
    /// Returns the components as a new array [x, y, z].
    /// </summary>
    public double[] ToArray() => [X, Y, Z];
}
