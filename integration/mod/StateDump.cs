// SousChefDump - read-only PlateUp! mod: every ~0.5 s writes a JSON snapshot of kitchen state
// to <Application.persistentDataPath>/sous_chef_state.json for the Python recommender to read.
//
// Written in C# 5 syntax so it can be compiled with the .NET Framework csc.exe that ships with
// Windows (no SDK needed). Type/method names were taken from the game's own DLL metadata
// (CPatience, CItem, CAppliance, QueryHelper, GenericSystemBase, IModSystem, IModInitializer);
// field MEANINGS (e.g. units of CPatience.RemainingTime) are still unverified at runtime.
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using Kitchen;
using KitchenMods;
using Unity.Collections;
using Unity.Entities;
using UnityEngine;

namespace SousChefDump
{
    public class ModEntry : IModInitializer
    {
        public void PreInject()  { Debug.Log("[SousChefDump] PreInject"); }
        public void PostInject() { Debug.Log("[SousChefDump] PostInject - state file: " + StateDumpSystem.OutPath); }
        public void PostActivate(Mod mod) { Debug.Log("[SousChefDump] PostActivate"); }
    }

    public class StateDumpSystem : GenericSystemBase, IModSystem
    {
        public static string OutPath
        {
            get { return Path.Combine(Application.persistentDataPath, "sous_chef_state.json"); }
        }

        private EntityQuery patients;
        private EntityQuery items;
        private EntityQuery appliances;
        private float nextWrite;
        private int frames;

        protected override void Initialise()
        {
            base.Initialise();
            patients   = GetEntityQuery(new QueryHelper().All(typeof(CPatience)));
            items      = GetEntityQuery(new QueryHelper().All(typeof(CItem)));
            appliances = GetEntityQuery(new QueryHelper().All(typeof(CAppliance)));
        }

        private bool announced;

        protected override void OnUpdate()
        {
            if (!announced)
            {
                announced = true;
                Debug.Log("[SousChefDump] system running; writing snapshots to " + OutPath);
            }
            frames++;
            if (UnityEngine.Time.realtimeSinceStartup < nextWrite) return;
            nextWrite = UnityEngine.Time.realtimeSinceStartup + 0.5f;
            try { Dump(); }
            catch (Exception e) { Debug.LogError("[SousChefDump] " + e); }
        }

        private bool HasC<T>(Entity e) where T : struct, IComponentData
        {
            return EntityManager.HasComponent<T>(e);
        }

        private void Dump()
        {
            StringBuilder sb = new StringBuilder(2048);
            sb.Append("{\"t\":").Append(UnityEngine.Time.realtimeSinceStartup.ToString("F2", System.Globalization.CultureInfo.InvariantCulture));
            sb.Append(",\"frames\":").Append(frames);
            // singleton markers from the official docs: present only in the restaurant scene / during the day
            sb.Append(",\"kitchen\":").Append(HasSingleton<SKitchenMarker>() ? "true" : "false");
            sb.Append(",\"day\":").Append(HasSingleton<SIsDayTime>() ? "true" : "false");

            // ---- everything that has a CPatience (customer groups, queues, ...) ----
            sb.Append(",\"patience\":[");
            using (NativeArray<Entity> ents = patients.ToEntityArray(Allocator.Temp))
            {
                for (int i = 0; i < ents.Length; i++)
                {
                    Entity e = ents[i];
                    CPatience p = EntityManager.GetComponentData<CPatience>(e);
                    if (i > 0) sb.Append(',');
                    sb.Append("{\"id\":").Append(e.Index);
                    sb.Append(",\"remaining\":").Append(F(p.RemainingTime));
                    sb.Append(",\"start\":").Append(F(p.StartTime));
                    sb.Append(",\"active\":").Append(p.Active ? "true" : "false");
                    sb.Append(",\"phase\":\"").Append(Phase(e)).Append("\"}");
                }
            }
            sb.Append(']');

            // ---- histogram of item IDs and appliance IDs (to discover which IDs are plates, ovens...) ----
            sb.Append(",\"items\":");
            Histogram(sb, items, true);
            sb.Append(",\"appliances\":");
            Histogram(sb, appliances, false);
            sb.Append('}');

            // write atomically so the reader never sees half a file
            string tmp = OutPath + ".tmp";
            File.WriteAllText(tmp, sb.ToString());
            if (File.Exists(OutPath)) File.Delete(OutPath);
            File.Move(tmp, OutPath);
        }

        private string Phase(Entity e)
        {
            if (HasC<CGroupPhaseQueue>(e) || HasC<CGroupWaitingForTable>(e)) return "queue";
            if (HasC<CGroupReadyToOrder>(e))   return "ready_to_order";
            if (HasC<CGroupChoosingOrder>(e))  return "choosing";
            if (HasC<CGroupAwaitingOrder>(e))  return "awaiting_order";
            if (HasC<CGroupPhaseFood>(e))      return "awaiting_food";
            if (HasC<CGroupEating>(e))         return "eating";
            if (HasC<CGroupLeaving>(e))        return "leaving";
            if (HasC<CCustomerGroup>(e))       return "group_other";
            return "other";
        }

        private void Histogram(StringBuilder sb, EntityQuery q, bool isItem)
        {
            Dictionary<int, int> h = new Dictionary<int, int>();
            using (NativeArray<Entity> ents = q.ToEntityArray(Allocator.Temp))
            {
                for (int i = 0; i < ents.Length; i++)
                {
                    int id = isItem
                        ? EntityManager.GetComponentData<CItem>(ents[i]).ID
                        : EntityManager.GetComponentData<CAppliance>(ents[i]).ID;
                    int c; h.TryGetValue(id, out c); h[id] = c + 1;
                }
            }
            sb.Append('{');
            bool first = true;
            foreach (KeyValuePair<int, int> kv in h)
            {
                if (!first) sb.Append(',');
                first = false;
                sb.Append('"').Append(kv.Key).Append("\":").Append(kv.Value);
            }
            sb.Append('}');
        }

        private static string F(float v)
        {
            return v.ToString("F2", System.Globalization.CultureInfo.InvariantCulture);
        }
    }
}
