// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

using System.Globalization;
using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;

namespace Vqf.Tests;

/// <summary>
/// Minimal reader for NumPy .npz files (little-endian float32/float64/bool/int64 arrays).
/// </summary>
internal static partial class Npz
{
    private const string DescrPattern = @"'descr':\s*'([^']*)'";
    private const string FortranOrderPattern = @"'fortran_order':\s*True";
    private const string ShapePattern = @"'shape':\s*\(([^)]*)\)";

#if NET
    [GeneratedRegex(DescrPattern)]
    private static partial Regex DescrRegex { get; }

    [GeneratedRegex(FortranOrderPattern)]
    private static partial Regex FortranOrderRegex { get; }

    [GeneratedRegex(ShapePattern)]
    private static partial Regex ShapeRegex { get; }
#else
    // .NET Framework has no regular expression source generator
    private static Regex DescrRegex { get; } = new(DescrPattern, RegexOptions.Compiled);

    private static Regex FortranOrderRegex { get; } = new(FortranOrderPattern, RegexOptions.Compiled);

    private static Regex ShapeRegex { get; } = new(ShapePattern, RegexOptions.Compiled);
#endif

    /// <summary>
    /// Loads all arrays of an .npz file, converted to double and flattened in row-major order.
    /// </summary>
    public static Dictionary<string, double[]> Load(string path)
    {
        var result = new Dictionary<string, double[]>();
        using ZipArchive archive = ZipFile.OpenRead(path);
        foreach (ZipArchiveEntry entry in archive.Entries)
        {
            using Stream stream = entry.Open();
            using var memory = new MemoryStream();
            stream.CopyTo(memory);
            result[Path.GetFileNameWithoutExtension(entry.Name)] = ParseNpy(memory.ToArray());
        }
        return result;
    }

    private static double[] ParseNpy(byte[] data)
    {
        if (data[0] != 0x93 || Encoding.ASCII.GetString(data, 1, 5) != "NUMPY")
        {
            throw new InvalidDataException("Not a .npy file.");
        }
        int major = data[6];
        int headerLength = major == 1 ? BitConverter.ToUInt16(data, 8) : (int)BitConverter.ToUInt32(data, 8);
        int offset = major == 1 ? 10 : 12;
        string header = Encoding.ASCII.GetString(data, offset, headerLength);
        offset += headerLength;

        string descr = DescrRegex.Match(header).Groups[1].Value;
        bool fortranOrder = FortranOrderRegex.IsMatch(header);
        int[] shape = [.. ShapeRegex.Match(header).Groups[1].Value
            .Split([','], StringSplitOptions.RemoveEmptyEntries)
            .Select(dim => int.Parse(dim.Trim(), CultureInfo.InvariantCulture))];
        int count = shape.Aggregate(1, (a, b) => a * b);
        if (fortranOrder && shape.Length > 2)
        {
            throw new NotSupportedException("Fortran order is only supported for up to 2 dimensions.");
        }

        double[] values = new double[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = descr switch
            {
                "<f8" => BitConverter.ToDouble(data, offset + (8 * i)),
                "<f4" => BitConverter.ToSingle(data, offset + (4 * i)),
                "<i8" => BitConverter.ToInt64(data, offset + (8 * i)),
                "|b1" => data[offset + i] != 0 ? 1.0 : 0.0,
                _ => throw new NotSupportedException($"Unsupported dtype {descr}."),
            };
        }

        if (fortranOrder && shape.Length == 2)
        {
            // convert from column-major to row-major order
            int rows = shape[0];
            int cols = shape[1];
            double[] rowMajor = new double[count];
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    rowMajor[(r * cols) + c] = values[(c * rows) + r];
                }
            }
            values = rowMajor;
        }
        return values;
    }
}
