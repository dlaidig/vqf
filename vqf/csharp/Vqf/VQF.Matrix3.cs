// SPDX-FileCopyrightText: 2021 Daniel Laidig <laidig@control.tu-berlin.de>
// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf;

// 3x3 matrix operations (matrices are stored in row-major order).
public partial class VQF
{
    /// <summary>
    /// Sets a 3x3 matrix (row-major) to a scaled version of the identity matrix.
    /// </summary>
    internal static void Matrix3SetToScaledIdentity(double scale, Span<double> output)
    {
        output[0] = scale;
        output[1] = 0.0;
        output[2] = 0.0;
        output[3] = 0.0;
        output[4] = scale;
        output[5] = 0.0;
        output[6] = 0.0;
        output[7] = 0.0;
        output[8] = scale;
    }

    /// <summary>
    /// Performs 3x3 matrix multiplication (M_out = M1 M2, row-major). The output may alias one of the inputs.
    /// </summary>
    internal static void Matrix3Multiply(ReadOnlySpan<double> in1, ReadOnlySpan<double> in2, Span<double> output)
    {
        Span<double> tmp = stackalloc double[9];
        tmp[0] = in1[0] * in2[0] + in1[1] * in2[3] + in1[2] * in2[6];
        tmp[1] = in1[0] * in2[1] + in1[1] * in2[4] + in1[2] * in2[7];
        tmp[2] = in1[0] * in2[2] + in1[1] * in2[5] + in1[2] * in2[8];
        tmp[3] = in1[3] * in2[0] + in1[4] * in2[3] + in1[5] * in2[6];
        tmp[4] = in1[3] * in2[1] + in1[4] * in2[4] + in1[5] * in2[7];
        tmp[5] = in1[3] * in2[2] + in1[4] * in2[5] + in1[5] * in2[8];
        tmp[6] = in1[6] * in2[0] + in1[7] * in2[3] + in1[8] * in2[6];
        tmp[7] = in1[6] * in2[1] + in1[7] * in2[4] + in1[8] * in2[7];
        tmp[8] = in1[6] * in2[2] + in1[7] * in2[5] + in1[8] * in2[8];
        tmp.CopyTo(output);
    }

    /// <summary>
    /// Performs 3x3 matrix multiplication after transposing the first matrix (M_out = M1ᵀ M2, row-major). The
    /// output may alias one of the inputs.
    /// </summary>
    internal static void Matrix3MultiplyTpsFirst(ReadOnlySpan<double> in1, ReadOnlySpan<double> in2,
        Span<double> output)
    {
        Span<double> tmp = stackalloc double[9];
        tmp[0] = in1[0] * in2[0] + in1[3] * in2[3] + in1[6] * in2[6];
        tmp[1] = in1[0] * in2[1] + in1[3] * in2[4] + in1[6] * in2[7];
        tmp[2] = in1[0] * in2[2] + in1[3] * in2[5] + in1[6] * in2[8];
        tmp[3] = in1[1] * in2[0] + in1[4] * in2[3] + in1[7] * in2[6];
        tmp[4] = in1[1] * in2[1] + in1[4] * in2[4] + in1[7] * in2[7];
        tmp[5] = in1[1] * in2[2] + in1[4] * in2[5] + in1[7] * in2[8];
        tmp[6] = in1[2] * in2[0] + in1[5] * in2[3] + in1[8] * in2[6];
        tmp[7] = in1[2] * in2[1] + in1[5] * in2[4] + in1[8] * in2[7];
        tmp[8] = in1[2] * in2[2] + in1[5] * in2[5] + in1[8] * in2[8];
        tmp.CopyTo(output);
    }

    /// <summary>
    /// Performs 3x3 matrix multiplication after transposing the second matrix (M_out = M1 M2ᵀ, row-major). The
    /// output may alias one of the inputs.
    /// </summary>
    internal static void Matrix3MultiplyTpsSecond(ReadOnlySpan<double> in1, ReadOnlySpan<double> in2,
        Span<double> output)
    {
        Span<double> tmp = stackalloc double[9];
        tmp[0] = in1[0] * in2[0] + in1[1] * in2[1] + in1[2] * in2[2];
        tmp[1] = in1[0] * in2[3] + in1[1] * in2[4] + in1[2] * in2[5];
        tmp[2] = in1[0] * in2[6] + in1[1] * in2[7] + in1[2] * in2[8];
        tmp[3] = in1[3] * in2[0] + in1[4] * in2[1] + in1[5] * in2[2];
        tmp[4] = in1[3] * in2[3] + in1[4] * in2[4] + in1[5] * in2[5];
        tmp[5] = in1[3] * in2[6] + in1[4] * in2[7] + in1[5] * in2[8];
        tmp[6] = in1[6] * in2[0] + in1[7] * in2[1] + in1[8] * in2[2];
        tmp[7] = in1[6] * in2[3] + in1[7] * in2[4] + in1[8] * in2[5];
        tmp[8] = in1[6] * in2[6] + in1[7] * in2[7] + in1[8] * in2[8];
        tmp.CopyTo(output);
    }

    /// <summary>
    /// Calculates the inverse of a 3x3 matrix (M_out = M⁻¹, row-major). The output may alias the input.
    /// </summary>
    /// <returns>false (and a zero output matrix) if the matrix is singular, true otherwise</returns>
    internal static bool Matrix3Inv(ReadOnlySpan<double> input, Span<double> output)
    {
        // in = [a b c; d e f; g h i]
        double a = input[4] * input[8] - input[5] * input[7]; // (e*i - f*h)
        double d = input[2] * input[7] - input[1] * input[8]; // -(b*i - c*h)
        double g = input[1] * input[5] - input[2] * input[4]; // (b*f - c*e)
        double b = input[5] * input[6] - input[3] * input[8]; // -(d*i - f*g)
        double e = input[0] * input[8] - input[2] * input[6]; // (a*i - c*g)
        double h = input[2] * input[3] - input[0] * input[5]; // -(a*f - c*d)
        double c = input[3] * input[7] - input[4] * input[6]; // (d*h - e*g)
        double f = input[1] * input[6] - input[0] * input[7]; // -(a*h - b*g)
        double i = input[0] * input[4] - input[1] * input[3]; // (a*e - b*d)

        double det = input[0] * a + input[1] * b + input[2] * c; // a*A + b*B + c*C;

        if (det is >= -Eps and <= Eps)
        {
            output.Slice(0, 9).Clear();
            return false;
        }

        // out = [A D G; B E H; C F I]/det
        output[0] = a / det;
        output[1] = d / det;
        output[2] = g / det;
        output[3] = b / det;
        output[4] = e / det;
        output[5] = h / det;
        output[6] = c / det;
        output[7] = f / det;
        output[8] = i / det;

        return true;
    }
}
