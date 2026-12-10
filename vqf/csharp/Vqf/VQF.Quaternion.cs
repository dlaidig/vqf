// SPDX-FileCopyrightText: 2021 Daniel Laidig <laidig@control.tu-berlin.de>
// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

// Quaternion and vector operations (quaternions are stored as [w, x, y, z]).
public partial class VQF
{
    /// <summary>
    /// Performs quaternion multiplication (q_out = q1 ⊗ q2). The output may alias one of the inputs.
    /// </summary>
    internal static void QuatMultiply(ReadOnlySpan<double> q1, ReadOnlySpan<double> q2, Span<double> output)
    {
        double w = q1[0] * q2[0] - q1[1] * q2[1] - q1[2] * q2[2] - q1[3] * q2[3];
        double x = q1[0] * q2[1] + q1[1] * q2[0] + q1[2] * q2[3] - q1[3] * q2[2];
        double y = q1[0] * q2[2] - q1[1] * q2[3] + q1[2] * q2[0] + q1[3] * q2[1];
        double z = q1[0] * q2[3] + q1[1] * q2[2] - q1[2] * q2[1] + q1[3] * q2[0];
        output[0] = w;
        output[1] = x;
        output[2] = y;
        output[3] = z;
    }

    /// <summary>
    /// Calculates the quaternion conjugate (q_out = q*). The output may alias the input.
    /// </summary>
    internal static void QuatConj(ReadOnlySpan<double> q, Span<double> output)
    {
        double w = q[0];
        double x = -q[1];
        double y = -q[2];
        double z = -q[3];
        output[0] = w;
        output[1] = x;
        output[2] = y;
        output[3] = z;
    }

    /// <summary>
    /// Sets the output quaternion to the identity quaternion [1, 0, 0, 0].
    /// </summary>
    internal static void QuatSetToIdentity(Span<double> output)
    {
        output[0] = 1;
        output[1] = 0;
        output[2] = 0;
        output[3] = 0;
    }

    /// <summary>
    /// Applies a heading rotation by the angle delta (in rad) to a quaternion
    /// (q_out = [cos(δ/2), 0, 0, sin(δ/2)] ⊗ q). The output may alias the input.
    /// </summary>
    internal static void QuatApplyDelta(ReadOnlySpan<double> q, double delta, Span<double> output)
    {
        double c = Math.Cos(delta / 2);
        double s = Math.Sin(delta / 2);
        double w = c * q[0] - s * q[3];
        double x = c * q[1] - s * q[2];
        double y = c * q[2] + s * q[1];
        double z = c * q[3] + s * q[0];
        output[0] = w;
        output[1] = x;
        output[2] = y;
        output[3] = z;
    }

    /// <summary>
    /// Rotates a vector with a given quaternion ([0 v_out] = q ⊗ [0 v] ⊗ q*). The output may alias the input
    /// vector.
    /// </summary>
    internal static void QuatRotate(ReadOnlySpan<double> q, ReadOnlySpan<double> v, Span<double> output)
    {
        double x = (1 - 2 * q[2] * q[2] - 2 * q[3] * q[3]) * v[0] + 2 * v[1] * (q[2] * q[1] - q[0] * q[3])
            + 2 * v[2] * (q[0] * q[2] + q[3] * q[1]);
        double y = 2 * v[0] * (q[0] * q[3] + q[2] * q[1]) + v[1] * (1 - 2 * q[1] * q[1] - 2 * q[3] * q[3])
            + 2 * v[2] * (q[2] * q[3] - q[1] * q[0]);
        double z = 2 * v[0] * (q[3] * q[1] - q[0] * q[2]) + 2 * v[1] * (q[0] * q[1] + q[3] * q[2])
            + v[2] * (1 - 2 * q[1] * q[1] - 2 * q[2] * q[2]);
        output[0] = x;
        output[1] = y;
        output[2] = z;
    }

    /// <summary>
    /// Calculates the Euclidean norm of a vector.
    /// </summary>
    internal static double Norm(ReadOnlySpan<double> vec)
    {
        double s = 0;
        foreach (double x in vec)
        {
            s += x * x;
        }
        return Math.Sqrt(s);
    }

    /// <summary>
    /// Normalizes a vector in-place. Vectors with a norm smaller than the machine epsilon are not modified.
    /// </summary>
    internal static void Normalize(Span<double> vec)
    {
        double n = Norm(vec);
        if (n < Eps)
        {
            return;
        }
        for (int i = 0; i < vec.Length; i++)
        {
            vec[i] /= n;
        }
    }

    /// <summary>
    /// Clips a vector in-place.
    /// </summary>
    /// <param name="vec">vector that will be clipped</param>
    /// <param name="min">smallest allowed value</param>
    /// <param name="max">largest allowed value</param>
    internal static void Clip(Span<double> vec, double min, double max)
    {
        for (int i = 0; i < vec.Length; i++)
        {
            if (vec[i] < min)
            {
                vec[i] = min;
            }
            else if (vec[i] > max)
            {
                vec[i] = max;
            }
        }
    }
}
