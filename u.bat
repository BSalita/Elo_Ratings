@echo off
rem u.bat /dryrun lists what would be copied (xcopy /L) and built, and copies or builds nothing.
set "XC="
set "DRY="
if /i "%~1"=="/dryrun" (
    set "XC=/L"
    set "DRY=--dry-run"
    echo DRY RUN: nothing is copied or built.
)
set "acbl_source=e:\bridge\data\acbl"
set "shared=%~dp0..\data"
set "ffbridge_quality_source=e:\bridge\data\ffbridge\quality_cache"
set "ffbridge_quality_destination=%shared%\ffbridge\quality_cache"
set "ffbridge_hier_source=e:\bridge\data\ffbridge\postmortem_archive_hierarchical"
set "ffbridge_hier_destination=%shared%\ffbridge\postmortem_archive_hierarchical"
set "ffbridge_models_source=e:\bridge\data\ffbridge\SavedModels"
set "ffbridge_models_destination=%shared%\ffbridge\SavedModels"

rem ACBL field-skill sidecars (field_skills.py, read by the ACBL Elo API): rebuild any that are older than their
rem event type's Elo file, so an Elo refresh never ships sidecars from the previous ratings. Club needs ~50 GB of
rem memory and ~20 minutes; up-to-date sidecars cost nothing.
set "elo_py=%~dp0.venv\Scripts\python.exe"
if not exist "%elo_py%" exit /b 1
if not exist "D:\duckdb-tmp\" mkdir "D:\duckdb-tmp"
"%elo_py%" "%~dp0build_acbl_field_skills.py" "%acbl_source%" --if-stale --temp "D:\duckdb-tmp" %DRY%
if errorlevel 1 exit /b 1

rem ACBL club award file (masterpoints by color on the ACBL Elo page): made anew when the club tables are newer than
rem it, about 3 minutes and 18 GB of memory. The tournament file is left alone: the Elo step takes start ratings
rem from it, so a new one moves ratings.
"%elo_py%" "%~dp0acbl_awards.py" --club --if-stale --out-dir "%acbl_source%" %DRY%
if errorlevel 1 exit /b 1

rem Publish into the sibling src\data hub. Start scripts mount that tree.
rem postmortem_start.ps1 owns _wslc_host\SavedModels.
if not exist "%shared%\" (
    mkdir "%shared%"
    if errorlevel 1 exit /b 1
)
for %%F in (
    acbl_club_elo_ratings.parquet
    acbl_tournament_elo_ratings.parquet
    acbl_club_player_elo_ratings.parquet
    acbl_tournament_player_elo_ratings.parquet
    acbl_club_pair_elo_ratings.parquet
    acbl_tournament_pair_elo_ratings.parquet
    acbl_club_elo_shrinkage.json
    acbl_tournament_elo_shrinkage.json
    acbl_club_player_awards.parquet
    acbl_tournament_player_awards.parquet
    acbl_club_field_skills_players.parquet
    acbl_club_field_skills_pairs.parquet
    acbl_tournament_field_skills_players.parquet
    acbl_tournament_field_skills_pairs.parquet
) do (
    xcopy "%acbl_source%\%%F" "%shared%\" /D /Y %XC%
    if errorlevel 1 exit /b 1
)

if not exist "%ffbridge_quality_destination%\" (
    mkdir "%ffbridge_quality_destination%"
    if errorlevel 1 exit /b 1
)

rem Synchronize the completed FFBridge quality artifacts used by the app,
rem API, and MCP reports.
for %%F in (
    ffbridge_quality_boards.parquet
    ffbridge_quality_players.parquet
    ffbridge_quality_pairs.parquet
    ffbridge_quality_metadata.json
) do (
    if not exist "%ffbridge_quality_source%\%%F" exit /b 1
    xcopy "%ffbridge_quality_source%\%%F" "%ffbridge_quality_destination%\" /D /Y %XC%
    if errorlevel 1 exit /b 1
)

rem Production archive only: latest-revision v4 fragments, a matching manifest,
rem and metadata.json (written last). Domain shards, dataset/, sqlite and logs
rem are builder artifacts and are not published. Fails if metadata is not v4.
set "pub_py=%USERPROFILE%\.venvs\bridge-postmortem\Scripts\python.exe"
if not exist "%pub_py%" exit /b 1
if not exist "%ffbridge_hier_source%\metadata.json" exit /b 1
if not exist "%ffbridge_hier_source%\manifest.parquet" exit /b 1
"%pub_py%" "%~dp0publish_ffbridge_hierarchical.py" --source "%ffbridge_hier_source%" --destination "%ffbridge_hier_destination%" %DRY%
if errorlevel 1 exit /b 1

if exist "%ffbridge_models_source%\" (
    if not exist "%ffbridge_models_destination%\" mkdir "%ffbridge_models_destination%"
    xcopy "%ffbridge_models_source%\*" "%ffbridge_models_destination%\" /D /Y /I %XC%
    if errorlevel 1 exit /b 1
)

rem Publish the same artifacts to prod src\data. Do not /MIR — that would
rem replace _wslc_host, which postmortem_start.ps1 stages for the mount.
set "prod_elo=\\X1-pro-470-1tb\c\sw\bridge\ML-Contract-Bridge\src\data"
if not exist "%prod_elo%\" (
    mkdir "%prod_elo%"
    if errorlevel 1 exit /b 1
)
for %%F in (
    acbl_club_elo_ratings.parquet
    acbl_tournament_elo_ratings.parquet
    acbl_club_player_elo_ratings.parquet
    acbl_tournament_player_elo_ratings.parquet
    acbl_club_pair_elo_ratings.parquet
    acbl_tournament_pair_elo_ratings.parquet
    acbl_club_elo_shrinkage.json
    acbl_tournament_elo_shrinkage.json
    acbl_club_player_awards.parquet
    acbl_tournament_player_awards.parquet
    acbl_club_field_skills_players.parquet
    acbl_club_field_skills_pairs.parquet
    acbl_tournament_field_skills_players.parquet
    acbl_tournament_field_skills_pairs.parquet
) do (
    xcopy "%shared%\%%F" "%prod_elo%\" /D /Y %XC%
    if errorlevel 1 exit /b 1
)
if not exist "%prod_elo%\ffbridge\quality_cache\" (
    mkdir "%prod_elo%\ffbridge\quality_cache"
    if errorlevel 1 exit /b 1
)
for %%F in (
    ffbridge_quality_boards.parquet
    ffbridge_quality_players.parquet
    ffbridge_quality_pairs.parquet
    ffbridge_quality_metadata.json
) do (
    xcopy "%ffbridge_quality_destination%\%%F" "%prod_elo%\ffbridge\quality_cache\" /D /Y %XC%
    if errorlevel 1 exit /b 1
)
"%pub_py%" "%~dp0publish_ffbridge_hierarchical.py" --source "%ffbridge_hier_source%" --destination "%prod_elo%\ffbridge\postmortem_archive_hierarchical" %DRY%
if errorlevel 1 exit /b 1
if exist "%ffbridge_models_destination%\" (
    if not exist "%prod_elo%\ffbridge\SavedModels\" mkdir "%prod_elo%\ffbridge\SavedModels"
    xcopy "%ffbridge_models_destination%\*" "%prod_elo%\ffbridge\SavedModels\" /D /Y /I %XC%
    if errorlevel 1 exit /b 1
)

exit /b 0
