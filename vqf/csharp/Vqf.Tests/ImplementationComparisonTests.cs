// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf.Tests;

/// <summary>
/// Compares the C# implementation with reference outputs of the C++ implementation (see generate_reference.py).
/// </summary>
[TestClass]
public sealed class ImplementationComparisonTests
{
    private enum MagInput
    {
        None,
        Normal,
        Disturbed,
    }

    // must match CONFIGS in generate_reference.py
    private static readonly Dictionary<string, (Func<VQFParams, VQFParams> Configure, MagInput Mag, double? SetTauAcc)>
        Configs = new()
        {
            ["default"] = (p => p, MagInput.Normal, null),
            ["default_6d"] = (p => p, MagInput.None, null),
            ["basic"] = (p => p with
            {
                MotionBiasEstEnabled = false,
                RestBiasEstEnabled = false,
                MagDistRejectionEnabled = false,
            }, MagInput.Normal, null),
            ["no_motion_bias"] = (p => p with { MotionBiasEstEnabled = false }, MagInput.Normal, null),
            ["no_rest_bias"] = (p => p with { RestBiasEstEnabled = false }, MagInput.Normal, null),
            ["no_mag_dist_rejection"] = (p => p with { MagDistRejectionEnabled = false }, MagInput.Normal, null),
            ["no_mag_current_tau"] = (p => p with { MagCurrentTau = -1.0 }, MagInput.Normal, null),
            ["custom_tau"] = (p => p with { TauAcc = 1.0, TauMag = 2.0, RestFilterTau = 0.2 }, MagInput.Normal, null),
            ["set_tau_acc"] = (p => p, MagInput.Normal, 1.0),
            ["mag_disturbance"] = (p => p, MagInput.Disturbed, null),
        };

    // must match OFFLINE_CONFIGS in generate_reference.py
    private static readonly Dictionary<string, (Func<VQFParams, VQFParams> Configure, MagInput Mag)> OfflineConfigs =
        new()
        {
            ["offline_default"] = (p => p, MagInput.Normal),
            ["offline_default_6d"] = (p => p, MagInput.None),
            ["offline_no_mag_dist_rejection"] = (p => p with { MagDistRejectionEnabled = false }, MagInput.Normal),
            ["offline_custom_tau"] = (p => p with { TauAcc = 1.0, TauMag = 2.0, BiasSigmaInit = 1.0 }, MagInput.Normal),
            ["offline_mag_disturbance"] = (p => p, MagInput.Disturbed),
        };

    // must match BASIC_CONFIGS in generate_reference.py
    private static readonly Dictionary<string, (Func<VQFParams, VQFParams> Configure, MagInput Mag)> BasicConfigs =
        new()
        {
            ["basicvqf_default"] = (p => p, MagInput.Normal),
            ["basicvqf_6d"] = (p => p, MagInput.None),
            ["basicvqf_custom_tau"] = (p => p with { TauAcc = 1.0, TauMag = 2.0 }, MagInput.Normal),
        };

    public static IEnumerable<object[]> ConfigNames => Configs.Keys.Select(name => new object[] { name });

    public static IEnumerable<object[]> OfflineConfigNames => OfflineConfigs.Keys.Select(name => new object[] { name });

    [TestMethod]
    [DynamicData(nameof(ConfigNames))]
    public void UpdateBatchMatchesCpp(string name)
    {
        (Func<VQFParams, VQFParams> configure, MagInput magInput, double? setTauAcc) = Configs[name];
        var vqf = new VQF(configure(new VQFParams()), TestData.Ts);

        Vector3D[] gyr = TestData.Gyr;
        Vector3D[] acc = TestData.Acc;
        Vector3D[]? mag = SelectMag(magInput);

        Dictionary<string, double[]> result;
        if (setTauAcc.HasValue)
        {
            int half = gyr.Length / 2;
            Dictionary<string, double[]> first = TestData.Flatten(
                vqf.UpdateBatch(gyr.AsSpan(0, half), acc.AsSpan(0, half), mag.AsSpan(0, half)));
            vqf.SetTauAcc(setTauAcc.Value);
            Dictionary<string, double[]> second = TestData.Flatten(
                vqf.UpdateBatch(gyr.AsSpan(half), acc.AsSpan(half), mag.AsSpan(half)));
            result = first.ToDictionary(e => e.Key, e => e.Value.Concat(second[e.Key]).ToArray());
        }
        else
        {
            result = TestData.Flatten(vqf.UpdateBatch(gyr, acc, mag));
        }

        AssertBatchResult(name, result, mag is not null);
        AssertState(name, vqf.GetState());
    }

    public static IEnumerable<object[]> BasicConfigNames => BasicConfigs.Keys.Select(name => new object[] { name });

    /// <summary>
    /// The full version with bias estimation and magnetic disturbance rejection disabled must be equivalent to the
    /// basic version (C++ BasicVQF), which is therefore not ported separately.
    /// </summary>
    [TestMethod]
    [DynamicData(nameof(BasicConfigNames))]
    public void FullVersionWithoutBiasAndRejectionMatchesCppBasicVQF(string name)
    {
        (Func<VQFParams, VQFParams> configure, MagInput magInput) = BasicConfigs[name];
        VQFParams parameters = configure(new VQFParams
        {
            MotionBiasEstEnabled = false,
            RestBiasEstEnabled = false,
            MagDistRejectionEnabled = false,
        });
        Vector3D[]? mag = SelectMag(magInput);
        Dictionary<string, double[]> result = TestData.Flatten(
            new VQF(parameters, TestData.Ts).UpdateBatch(TestData.Gyr, TestData.Acc, mag));

        string[] keys = mag is null ? ["quat6D"] : ["quat6D", "quat9D", "delta"];
        foreach (string key in keys)
        {
            TestData.AssertClose(TestData.Reference[$"{name}__{key}"], result[key], $"{name}: {key}");
        }
    }

    [TestMethod]
    [DynamicData(nameof(OfflineConfigNames))]
    public void OfflineMatchesCpp(string name)
    {
        (Func<VQFParams, VQFParams> configure, MagInput magInput) = OfflineConfigs[name];
        VQFParams parameters = configure(new VQFParams());

        Vector3D[]? mag = SelectMag(magInput);
        Dictionary<string, double[]> result = TestData.Flatten(mag is null
            ? OfflineVQF.Run(TestData.Gyr, TestData.Acc, TestData.Ts, parameters)
            : OfflineVQF.Run(TestData.Gyr, TestData.Acc, mag, TestData.Ts, parameters));

        AssertBatchResult(name, result, mag is not null);
    }

    private static Vector3D[]? SelectMag(MagInput magInput) => magInput switch
    {
        MagInput.Normal => TestData.Mag,
        MagInput.Disturbed => TestData.DisturbedMag,
        _ => null,
    };

    private static void AssertBatchResult(string name, Dictionary<string, double[]> result, bool useMag)
    {
        string[] keys = useMag
            ? ["quat6D", "bias", "biasSigma", "restDetected", "quat9D", "delta", "magDistDetected"]
            : ["quat6D", "bias", "biasSigma", "restDetected"];
        string[] actualKeys = [.. result.Keys];
        Assert.AreEquivalent(keys, actualKeys, $"{name}: outputs");
        foreach (string key in keys)
        {
            TestData.AssertClose(TestData.Reference[$"{name}__{key}"], result[key], $"{name}: {key}");
        }
    }

    private static void AssertState(string name, VQFState state)
    {
        string prefix = $"{name}__state__";
        int comparedCount = 0;
        foreach (KeyValuePair<string, double[]> entry in TestData.Reference.Where(
            e => e.Key.StartsWith(prefix, StringComparison.Ordinal)))
        {
            string key = entry.Key[prefix.Length..];
            string propertyName = char.ToUpperInvariant(key[0]) + key[1..];
            System.Reflection.PropertyInfo? property = typeof(VQFState).GetProperty(propertyName);
            Assert.IsNotNull(property, $"VQFState has no property {propertyName}");
            double[] actual = property.GetValue(state) switch
            {
                double[] array => array,
                double scalar => [scalar],
                bool flag => [flag ? 1.0 : 0.0],
                _ => throw new InvalidOperationException($"Unexpected type of {propertyName}"),
            };
            TestData.AssertClose(entry.Value, actual, $"{name}: state.{propertyName}");
            comparedCount++;
        }
        Assert.AreEqual(typeof(VQFState).GetProperties().Length, comparedCount,
            "Not all state properties have been compared.");
    }
}
