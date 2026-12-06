using WeatherExpansionMod.Runtime;

namespace WeatherExpansionMod
{
    /// <summary>
    /// Public, zero-external-dependency soft-compatibility bridge for external physical fluid/snow mods
    /// (such as RealisticFluidMod). When no external fluid mod is installed, this class is never called
    /// and WeatherExpansionMod runs identically to standalone mode.
    /// </summary>
    public static class WeatherFluidBridge
    {
        public static bool IsReady =>
            WeatherSimulationHost.Instance != null && WeatherSimulationHost.Instance.IsReady;

        /// <summary>
        /// Notifies WeatherExpansionMod that an external physical fluid/snow mod is active.
        /// While active, discrete rainfall/evaporation events are queued for the external mod
        /// instead of mutating FluidManager.main.fluid[,] directly, and ground snowAccum is
        /// transferred cleanly into physical snow particles.
        /// </summary>
        public static void SetExternalFluidModActive(bool active)
        {
            WeatherSimulationHost.ExternalFluidModActive = active;
        }

        /// <summary>
        /// Copies the latest tile-resolution temperature (deg C), wind (u, v in tiles/s),
        /// and newly deposited snow mass for global tile window [originTileX, originTileX+tilesW) x [originTileY, originTileY+tilesH).
        /// Non-blocking: requests async refresh from the CUDA worker and copies the latest completed snapshot.
        /// </summary>
        public static bool TryCopyWeatherWindow(
            int originTileX,
            int originTileY,
            int tilesW,
            int tilesH,
            float[] outTempC,
            float[] outWindU,
            float[] outWindV,
            float[] outSnowDeposit)
        {
            var host = WeatherSimulationHost.Instance;
            if (host == null || !host.IsReady) return false;
            return host.TryCopyFluidCouplingWindow(
                originTileX, originTileY, tilesW, tilesH,
                outTempC, outWindU, outWindV, outSnowDeposit);
        }

        /// <summary>
        /// Drains pending global-tile rainfall (+1) and evaporation (-1) events produced by WeatherExpansionMod.
        /// </summary>
        public static int DrainPendingHydrologyEvents(
            int[] outTileXs,
            int[] outTileYs,
            int[] outDeltas,
            int maxCount)
        {
            var host = WeatherSimulationHost.Instance;
            if (host == null || !host.IsReady) return 0;
            return host.DrainExternalHydrologyEvents(outTileXs, outTileYs, outDeltas, maxCount);
        }

        /// <summary>
        /// Injects localized vapor (qv/qc) and heat (deg C) impulses at global tile coordinates
        /// (e.g., from Magma + Water/Snow boiling reactions).
        /// </summary>
        public static void EnqueueSteamHeatImpulses(
            int[] tileXs,
            int[] tileYs,
            float[] vaporDeltas,
            float[] heatDeltasC,
            int count)
        {
            var host = WeatherSimulationHost.Instance;
            if (host == null || !host.IsReady || count <= 0) return;
            host.EnqueueExternalSteamHeat(tileXs, tileYs, vaporDeltas, heatDeltasC, count);
        }
    }
}
