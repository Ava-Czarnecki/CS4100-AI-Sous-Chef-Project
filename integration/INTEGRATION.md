# Putting the Sous Chef into real PlateUp!

**Status (honest):** the mod source **compiles against the real game assemblies** (re-checked on Dec 11 after the game
updated), but it needs further in-game testing. When I tried it at the beginning of this week, it was not working. I suspect
the issue is either an implementation mistake or that the mod is not reading the game's state properly. I plan to work on it
over break, but I will not be able to finish it before break. Items marked *unverified* still need to be checked in-game.

## Architecture (low-risk design)

```
PlateUp! (Unity ECS)                                       Python (this repo)
 SousChefDump.dll  --writes every 0.5 s-->  sous_chef_state.json  --read by-->  live_recommender.py
 (read-only system)    %USERPROFILE%\AppData\LocalLow\It's Happening\PlateUp\      greedy / Q policy
                                                                                   prints "Recommend: SERVE ..."
```
Read-only: the mod never changes the game. Q-learning stays in Python; only a JSON file crosses over.

## Verified
**From the official modding docs** (https://wiki.plateupgame.com/en/Modding/GettingStarted and /Modding/Systems):
* Mods are plain .NET `.dll` files. The game automatically loads any class implementing `IModSystem` / `IModComponent`.
  **No KitchenLib, Harmony or Workshop upload is needed** for a read-only local mod.
* Local mods go in **a named folder inside `Mods`, next to the game exe**: `PlateUp\Mods\<ModName>\<ModName>.dll`.
* Systems derive from `GenericSystemBase`, queries are built in `Initialise()` and read in `OnUpdate()`
  (`Entities.ForEach` does not work in mods, so manual queries are required, which this mod uses).
  Helper methods: `Require<T>(entity, out T)`, `Has<T>`, `HasSingleton<T>`, `GetOrDefault<T>`.
* Scene markers (singletons): `SKitchenMarker` (restaurant scene), `SIsDayTime`, `SIsNightTime`, `SPracticeMode`; the snapshot records
  `kitchen` and `day` flags from these.

**From the game's own log** (`Player.log`): `Loading mods... / Found 0 workshop mods / Searching for mods in
C:\Program Files (x86)\Steam\steamapps\common\PlateUp\PlateUp\Mods / Loaded 0 mods...`. This confirms the exact folder on this machine
(the folder does not exist yet; install creates it).

**From the installed game's DLL metadata:** Mono / .NET Framework; `KitchenMods.IModInitializer` (`PreInject`, `PostInject`, `PostActivate(Mod)`),
`Kitchen.GenericSystemBase`, `Kitchen.QueryHelper` (`.All/.Any/.None`); components that exist:
`CPatience {StartTime, RemainingTime, Active, Reason, Factors, LastUpdateRate}`, `CItem {ID, IsPartial, IsTransient, IsGroup, Items, Category}`,
`CItemHolder {HeldItem}`, `CAppliance {ID, Layer}`, `CPlayer`, `CItemUndergoingProcess {Process, Progress, ...}`, `CTakesDuration {Total, Remaining, ...}`,
group-phase markers (`CGroupPhaseQueue`, `CGroupReadyToOrder`, `CGroupChoosingOrder`, `CGroupAwaitingOrder`, `CGroupPhaseFood`, `CGroupEating`, `CGroupLeaving`),
`CCustomerGroup`, `CBelongsToGroup`, `COrderAcceptance`, `CDirtItem`.

**Build:** `integration\mod\build.bat` compiles with the .NET Framework `csc.exe` that ships with Windows (no SDK needed).

## Unverified (check in-game)
* That the mod actually loads and the snapshot file appears (`Player.log` should contain `[SousChefDump] PostInject` and `system running`).
* Units/meaning of `CPatience.RemainingTime/StartTime` (assumed seconds) and which phase marker sits on the same entity as `CPatience`.
* Whether `Application.persistentDataPath` is writable from the mod (expected yes).
* Which item IDs are plates / finished dishes (read them from the `items` histogram while playing).

## Steps
1. `cd integration\mod` and run `build.bat` -> `build\SousChefDump.dll`.
2. Run `install_mod.bat` (creates `PlateUp\Mods\SousChefDump\` and copies the DLL). Start PlateUp! (single player is fine) and begin a day.
3. Check `Player.log` for `SousChefDump`, and look for `sous_chef_state.json` in the same folder.
4. While playing, open the JSON: `"items"` is a histogram `{itemID: count}`. Put a plate on the counter, note which ID appears, etc. Fill `integration/stage_map.json`
   (`ready_item_ids`, `clean_plate_ids`, `dirty_plate_ids`).
5. `python integration\live_recommender.py` in a second window (or second monitor) to see live recommendations.
6. To undo everything: run `remove_mod.bat` (deletes only `PlateUp\Mods\SousChefDump\`), or launch the game with `-nomods`.

## The real research gap
The simulator's state (per-order stage RAW/PREPPED/COOKING/READY, clean/dirty plate counts) is **not directly observable** from the dump:
the mod sees customers' patience and phases, and item/appliance ID histograms, but not which dish belongs to which customer or how far
along its recipe it is. `live_recommender.py` approximates stages from item IDs. A faithful mapping would need to trace
`COrderAcceptance` / `CBelongsToGroup` / `CItemUndergoingProcess` links, which is not attempted. The simulator also abstracts away
PlateUp!'s real recipe steps, walking time, multiplayer, and the group-queue mechanics.
