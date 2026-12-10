// SPDX-FileCopyrightText: 2026 Roman Ondráček <Roman.Ondracek@vutbr.cz>
//
// SPDX-License-Identifier: MIT

namespace Vqf.Tests;

[TestClass]
public sealed class VQFTests
{
    private const double Tolerance = 1e-12;

    private static readonly double[][] Quats =
    [
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, -1],
        [Math.Sqrt(0.5), 0, Math.Sqrt(0.5), 0],
        [Math.Sqrt(0.5), 0, 0, -Math.Sqrt(0.5)],
        [0.5, 0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5, 0.5],
    ];

    private static readonly double[][] Matrices =
    [
        [1, 0, 0, 0, 1, 0, 0, 0, 1],
        [3, 0, 0, 0, 4, 0, 0, 0, 5],
        [0.1, 0.2, -0.15, 0.42, -0.01, 0.04, 0.02, -0.23, 0.18],
        [100, 200, -150, 420, -10, 40, 20, -230, 180],
    ];

    [TestMethod]
    public void QuatMultiplyMatchesFormulaAndAllowsAliasing()
    {
        foreach (double[] q1 in Quats)
        {
            foreach (double[] q2 in Quats)
            {
                double[] expected =
                [
                    (q1[0] * q2[0]) - (q1[1] * q2[1]) - (q1[2] * q2[2]) - (q1[3] * q2[3]),
                    (q1[0] * q2[1]) + (q1[1] * q2[0]) + (q1[2] * q2[3]) - (q1[3] * q2[2]),
                    (q1[0] * q2[2]) - (q1[1] * q2[3]) + (q1[2] * q2[0]) + (q1[3] * q2[1]),
                    (q1[0] * q2[3]) + (q1[1] * q2[2]) - (q1[2] * q2[1]) + (q1[3] * q2[0]),
                ];
                double[] output = new double[4];
                VQF.QuatMultiply(q1, q2, output);
                TestData.AssertClose(expected, output, "QuatMultiply", Tolerance);

                double[] aliased = (double[])q2.Clone();
                VQF.QuatMultiply(q1, aliased, aliased);
                TestData.AssertClose(expected, aliased, "QuatMultiply (aliased)", Tolerance);
            }
        }
    }

    [TestMethod]
    public void QuatConjAndIdentity()
    {
        foreach (double[] q in Quats)
        {
            double[] output = new double[4];
            VQF.QuatConj(q, output);
            TestData.AssertClose([q[0], -q[1], -q[2], -q[3]], output, "QuatConj", Tolerance);
            VQF.QuatSetToIdentity(output);
            Assert.AreSequenceEqual([1.0, 0, 0, 0], output);
        }
    }

    [TestMethod]
    public void QuatApplyDeltaEqualsMultiplicationWithHeadingQuaternion()
    {
        foreach (double[] q in Quats)
        {
            foreach (double deg in new double[] { 0, -17, 180, 421 })
            {
                double delta = deg * Math.PI / 180;
                double[] output = new double[4];
                VQF.QuatApplyDelta(q, delta, output);
                double[] expected = new double[4];
                VQF.QuatMultiply([Math.Cos(delta / 2), 0, 0, Math.Sin(delta / 2)], q, expected);
                TestData.AssertClose(expected, output, "QuatApplyDelta", Tolerance);
            }
        }
    }

    [TestMethod]
    public void QuatRotateEqualsQuaternionSandwich()
    {
        double[][] vectors = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 2, -3]];
        foreach (double[] q in Quats)
        {
            foreach (double[] v in vectors)
            {
                double[] output = new double[3];
                VQF.QuatRotate(q, v, output);

                double[] conj = new double[4];
                VQF.QuatConj(q, conj);
                double[] tmp = new double[4];
                VQF.QuatMultiply([0, v[0], v[1], v[2]], conj, tmp);
                VQF.QuatMultiply(q, tmp, tmp);
                TestData.AssertClose([tmp[1], tmp[2], tmp[3]], output, "QuatRotate", Tolerance);
            }
        }
    }

    [TestMethod]
    [DataRow(new double[] { 2 })]
    [DataRow(new double[] { -1, 2 })]
    [DataRow(new double[] { 1, 2, 3 })]
    [DataRow(new double[] { 1, 2, 3, 0 })]
    [DataRow(new double[] { -1, -2, -3, -4, -5 })]
    public void NormAndNormalize(double[] vec)
    {
        double expectedNorm = Math.Sqrt(vec.Sum(x => x * x));
        Assert.AreEqual(expectedNorm, VQF.Norm(vec), Tolerance);
        double[] normalized = (double[])vec.Clone();
        VQF.Normalize(normalized);
        TestData.AssertClose([.. vec.Select(x => x / expectedNorm)], normalized, "Normalize", Tolerance);
    }

    [TestMethod]
    public void NormalizeKeepsZeroVector()
    {
        double[] vec = new double[3];
        VQF.Normalize(vec);
        Assert.AreSequenceEqual(new double[3], vec);
    }

    [TestMethod]
    public void Clip()
    {
        double[] vec = [-1, 0.5, -5, 0.4, -2, -4, 5, 7, 12, 1, 0.2, 2, 3, 5];
        double[] expected = [.. vec.Select(x => Math.Min(Math.Max(x, -1.5), 2.5))];
        VQF.Clip(vec, -1.5, 2.5);
        Assert.AreSequenceEqual(expected, vec);
    }

    [TestMethod]
    public void GainFromTau()
    {
        foreach (double tau in new[] { 0.1, 1.0, 10.0 })
        {
            foreach (double ts in new[] { 0.01, 0.001 })
            {
                Assert.AreEqual(1 - Math.Exp(-ts / tau), VQF.GainFromTau(tau, ts), Tolerance);
            }
        }
        Assert.AreEqual(0.0, VQF.GainFromTau(-1, 0.01));
        Assert.AreEqual(1.0, VQF.GainFromTau(0, 0.01));
    }

    [TestMethod]
    public void FilterCoeffsHaveUnitDcGainAndPassthroughFallback()
    {
        double[] b = new double[3];
        double[] a = new double[2];
        VQF.FilterCoeffs(0.5, 0.01, b, a);
        Assert.AreEqual(1.0, (b[0] + b[1] + b[2]) / (1 + a[0] + a[1]), 1e-10);

        VQF.FilterCoeffs(0.004, 0.01, b, a);
        Assert.AreSequenceEqual([1.0, 0, 0], b);
        Assert.AreSequenceEqual([0.0, 0], a);
    }

    [TestMethod]
    public void FilterVecConvergesToConstantInput()
    {
        double[] b = new double[3];
        double[] a = new double[2];
        VQF.FilterCoeffs(0.1, 0.01, b, a);
        double[] state = [double.NaN, double.NaN, double.NaN, double.NaN];
        double[] output = new double[2];
        for (int i = 0; i < 1000; i++)
        {
            VQF.FilterVec([1.0, -2.0], 0.1, 0.01, b, a, state, output);
        }
        TestData.AssertClose([1.0, -2.0], output, "FilterVec", 1e-9);
    }

    [TestMethod]
    public void Matrix3Operations()
    {
        foreach (double[] m1 in Matrices)
        {
            foreach (double[] m2 in Matrices)
            {
                double[] output = new double[9];
                VQF.Matrix3Multiply(m1, m2, output);
                TestData.AssertClose(MatMul(m1, m2), output, "Matrix3Multiply", 1e-12);
                VQF.Matrix3MultiplyTpsFirst(m1, m2, output);
                TestData.AssertClose(MatMul(Transpose(m1), m2), output, "Matrix3MultiplyTpsFirst", 1e-12);
                VQF.Matrix3MultiplyTpsSecond(m1, m2, output);
                TestData.AssertClose(MatMul(m1, Transpose(m2)), output, "Matrix3MultiplyTpsSecond", 1e-12);
            }

            double[] inv = new double[9];
            Assert.IsTrue(VQF.Matrix3Inv(m1, inv));
            double[] identity = new double[9];
            VQF.Matrix3SetToScaledIdentity(1, identity);
            TestData.AssertClose(identity, MatMul(m1, inv), "Matrix3Inv", 1e-9);
        }

        double[] singular = [1, 2, 3, 2, 4, 6, 0, 0, 1];
        double[] result = [5, 5, 5, 5, 5, 5, 5, 5, 5];
        Assert.IsFalse(VQF.Matrix3Inv(singular, result));
        Assert.AreSequenceEqual(new double[9], result);
    }

    [TestMethod]
    public void QuaternionDOperations()
    {
        foreach (double[] a in Quats)
        {
            foreach (double[] b in Quats)
            {
                double[] expected = new double[4];
                VQF.QuatMultiply(a, b, expected);
                Assert.AreSequenceEqual(expected, (QuaternionD.FromSpan(a) * QuaternionD.FromSpan(b)).ToArray());
            }
            var q = QuaternionD.FromSpan(a);
            Assert.AreEqual(new QuaternionD(a[0], -a[1], -a[2], -a[3]), q.Conjugate);
            double[] rotated = new double[3];
            VQF.QuatRotate(a, [-1, 2, -3], rotated);
            Assert.AreSequenceEqual(rotated, q.Rotate(new Vector3D(-1, 2, -3)).ToArray());
        }
        Assert.AreEqual(new QuaternionD(1, 0, 0, 0), QuaternionD.Identity);
        Assert.AreEqual(5.0, new Vector3D(3, 0, 4).Norm);
    }

    [TestMethod]
    public void SampleWiseUpdateEqualsBatchUpdate()
    {
        Vector3D[] gyr = TestData.Gyr;
        Vector3D[] acc = TestData.Acc;
        Vector3D[] mag = TestData.Mag;
        int n = gyr.Length;

        VQFBatchResult batch = new VQF(TestData.Ts).UpdateBatch(gyr, acc, mag);
        var vqf = new VQF(TestData.Ts);
        for (int i = 0; i < n; i++)
        {
            vqf.Update(gyr[i], acc[i], mag[i]);
        }

        Assert.IsNotNull(batch.Quat9D);
        Assert.IsNotNull(batch.Delta);
        Assert.IsNotNull(batch.MagDistDetected);
        Assert.AreEqual(batch.Quat9D[n - 1], vqf.Quat9D);
        Assert.AreEqual(batch.Quat6D[n - 1], vqf.Quat6D);
        Assert.AreEqual(batch.Delta[n - 1], vqf.Delta);
        Assert.AreEqual(batch.RestDetected[n - 1], vqf.RestDetected);
        Assert.AreEqual(batch.MagDistDetected[n - 1], vqf.MagDistDetected);
        Assert.AreEqual(batch.Bias[n - 1], vqf.BiasEstimate);
        Assert.AreEqual(batch.BiasSigma[n - 1], vqf.BiasSigma);
    }

    [TestMethod]
    public void BatchWithoutMagnetometerHasNo9DOutputs()
    {
        VQFBatchResult result = new VQF(TestData.Ts).UpdateBatch(TestData.Gyr.AsSpan(0, 100), TestData.Acc.AsSpan(0, 100));
        Assert.HasCount(100, result.Quat6D);
        Assert.IsNull(result.Quat9D);
        Assert.IsNull(result.Delta);
        Assert.IsNull(result.MagDistDetected);
    }

    [TestMethod]
    public void StateRoundTripAndReset()
    {
        Vector3D[] gyr = [.. TestData.Gyr.Take(3000)];
        Vector3D[] acc = [.. TestData.Acc.Take(3000)];
        Vector3D[] mag = [.. TestData.Mag.Take(3000)];

        var vqf = new VQF(TestData.Ts);
        _ = vqf.UpdateBatch(gyr, acc, mag);

        // GetState returns a copy
        VQFState saved = vqf.GetState();
        saved.GyrQuat[0] = 42;
        Assert.AreNotEqual(42.0, vqf.Quat3D.W);
        saved = vqf.GetState();

        var other = new VQF(TestData.Ts);
        other.SetState(saved);
        Assert.AreSequenceEqual(vqf.UpdateBatch(gyr, acc, mag).Quat9D, other.UpdateBatch(gyr, acc, mag).Quat9D);

        vqf.ResetState();
        var fresh = new VQF(TestData.Ts);
        Assert.AreSequenceEqual(fresh.UpdateBatch(gyr, acc, mag).Quat9D, vqf.UpdateBatch(gyr, acc, mag).Quat9D);
    }

    [TestMethod]
    public void SetBiasEstimate()
    {
        var vqf = new VQF(0.01);
        vqf.SetBiasEstimate(new Vector3D(0.01, -0.02, 0.03), 0.001);
        Assert.AreEqual(new Vector3D(0.01, -0.02, 0.03), vqf.BiasEstimate);
        Assert.AreEqual(0.001, vqf.BiasSigma, 1e-12);

        vqf.SetBiasEstimate(Vector3D.Zero);
        Assert.AreEqual(Vector3D.Zero, vqf.BiasEstimate);
        Assert.AreEqual(0.001, vqf.BiasSigma, 1e-12);
    }

    [TestMethod]
    public void SetStateRejectsInvalidLayout()
    {
        var vqf = new VQF(0.01);
        VQFState state = vqf.GetState();
        typeof(VQFState).GetProperty(nameof(VQFState.BiasP))!.SetValue(state, new double[3]);
        _ = Assert.ThrowsExactly<ArgumentException>(() => vqf.SetState(state));
    }

    [TestMethod]
    [DataRow(0.0, 0.0)]
    [DataRow(4.0, 4.0 - (2 * Math.PI))]
    [DataRow(-4.0, -4.0 + (2 * Math.PI))]
    [DataRow(Math.PI, Math.PI)]
    public void WrapToPi(double angle, double expected) => Assert.AreEqual(expected, VQF.WrapToPi(angle), Tolerance);

    [TestMethod]
    public void ParamsAreImmutableAndSettersUpdateThem()
    {
        var parameters = new VQFParams { TauAcc = 1.5 };
        var vqf = new VQF(parameters, 0.01);
        Assert.AreEqual(1.5, vqf.Params.TauAcc);
        vqf.SetTauAcc(2);
        Assert.AreEqual(2.0, vqf.Params.TauAcc);
        Assert.AreEqual(1.5, parameters.TauAcc);
        Assert.AreEqual(parameters with { TauAcc = 2 }, vqf.Params);
    }

    [TestMethod]
    public void InvalidTauAccDoesNotChangeParams()
    {
        var vqf = new VQF(0.01);
        VQFCoefficients coeffs = vqf.GetCoefficients();
        _ = Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => vqf.SetTauAcc(-1));
        Assert.AreEqual(3.0, vqf.Params.TauAcc);
        Assert.AreSequenceEqual(coeffs.AccLpB, vqf.GetCoefficients().AccLpB);
    }

    [TestMethod]
    public void EmptyBatches()
    {
        VQFBatchResult offline = OfflineVQF.Run([], [], [], 0.01);
        Assert.IsEmpty(offline.Quat6D);
        Assert.IsNull(offline.Quat9D);
        Assert.IsEmpty(new VQF(0.01).UpdateBatch([], []).Quat6D);
    }

    [TestMethod]
    public void SamplingTimes()
    {
        VQFCoefficients coeffs = new VQF(0.01).GetCoefficients();
        Assert.AreEqual(0.01, coeffs.GyrTs);
        Assert.AreEqual(0.01, coeffs.AccTs);
        Assert.AreEqual(0.01, coeffs.MagTs);
        coeffs = new VQF(0.01, 0.02, 0.05).GetCoefficients();
        Assert.AreEqual(0.01, coeffs.GyrTs);
        Assert.AreEqual(0.02, coeffs.AccTs);
        Assert.AreEqual(0.05, coeffs.MagTs);
        _ = Assert.ThrowsExactly<ArgumentOutOfRangeException>(() => new VQF(0));
    }

    [TestMethod]
    public void InvalidInputLengthsThrow()
    {
        var vqf = new VQF(0.01);
        _ = Assert.ThrowsExactly<ArgumentException>(() => vqf.UpdateBatch(new Vector3D[2], new Vector3D[1]));
        _ = Assert.ThrowsExactly<ArgumentException>(
            () => vqf.UpdateBatch(new Vector3D[2], new Vector3D[2], new Vector3D[1]));
        _ = Assert.ThrowsExactly<ArgumentException>(
            () => OfflineVQF.Run(new Vector3D[2], new Vector3D[1], 0.01));
        _ = Assert.ThrowsExactly<ArgumentOutOfRangeException>(
            () => OfflineVQF.Run(new Vector3D[2], new Vector3D[2], 0));
        _ = Assert.ThrowsExactly<ArgumentException>(() => Vector3D.FromSpan([1, 2]));
    }

    private static double[] MatMul(double[] a, double[] b)
    {
        double[] output = new double[9];
        for (int i = 0; i < 3; i++)
        {
            for (int j = 0; j < 3; j++)
            {
                for (int k = 0; k < 3; k++)
                {
                    output[(3 * i) + j] += a[(3 * i) + k] * b[(3 * k) + j];
                }
            }
        }
        return output;
    }

    private static double[] Transpose(double[] m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}
