#!/usr/bin/env bash
# Quick check: lint, format, types and all but the slowest tests, in under two minutes. The Stop
# hook (scripts/on-stop.sh) runs it whenever Claude finishes with changed files. It is not the
# merge check: that is the full `uv run pytest` (~17 min), CLAUDE.md §15.
# Test files are spread over SHARDS processes; each prints its output only if it fails.
SHARDS=8

# Tests of 4 s or more in a serial run (measured 2026-12-22, simulated sectors 2026-12-24, simulated
# holdout 2026-12-25). They run in the full suite only.
SLOW=(
  tests/test_analog_forecast.py::test_truncating_data_after_the_match_date_changes_nothing
  tests/test_analog_sector.py::test_sector_analogs_do_not_look_ahead
  tests/test_analog_trendline.py::test_truncating_data_after_the_match_date_changes_nothing
  tests/test_holdout_heldout_markets.py::test_run_end_to_end_is_deterministic_and_lists_missing_series
  tests/test_holdout_scorecards.py::test_a_signal_earns_a_grade_on_the_holdout_and_a_null_does_not
  tests/test_holdout_scorecards.py::test_the_frozen_fit_never_learns_from_purged_or_holdout_labels
  tests/test_holdout_sector_scorecards.py::test_a_shared_signal_earns_a_grade_on_the_holdout_and_a_null_does_not
  tests/test_no_lookahead.py::test_asof_matches_reference
  tests/test_no_lookahead.py::test_future_data_never_changes_the_past
  tests/test_pooled_study.py::test_small_pooled_study_holds_size_and_report_renders
  tests/test_positions_margin.py::test_cli_margin_outlook_prints_the_check_and_logs_no_account_or_ticker
  tests/test_positions_outlook.py::test_cli_outlook_prints_each_account_and_logs_no_ticker
  tests/test_scorecards.py::test_a_failing_test_does_not_discard_the_others
  tests/test_scorecards.py::test_a_pool_makes_the_pooled_p_the_hurdle
  tests/test_scorecards.py::test_a_real_signal_scores_and_a_null_does_not
  tests/test_scorecards.py::test_a_saved_card_is_used_only_for_identical_inputs
  tests/test_scorecards.py::test_a_short_discovery_sample_skips_m2_instead_of_failing
  tests/test_scorecards.py::test_an_interrupted_run_resumes_with_identical_cards
  tests/test_sector_indicators.py::test_leadership_break_matches_a_plain_loop
  tests/test_sector_indicators.py::test_truncating_data_after_the_as_of_date_changes_nothing
  tests/test_sector_scorecards.py::test_a_shared_signal_passes_and_a_null_does_not
  tests/test_sector_scorecards.py::test_the_weekly_sector_feature_equals_the_live_path_on_every_week
  tests/test_simulated_holdout.py::test_a_full_card_with_unfair_or_missing_paths_gets_no_grade
  tests/test_simulated_holdout.py::test_a_holdout_card_takes_the_larger_p_everywhere
  tests/test_simulated_holdout.py::test_a_path_reads_as_the_pipeline_reads_that_market
  tests/test_simulated_holdout.py::test_full_tests_get_their_tiers_paths_and_the_others_a_thousand
  tests/test_simulated_holdout_sectors.py
  tests/test_simulated_sectors.py::test_a_card_takes_the_larger_p_everywhere
  tests/test_simulated_sectors.py::test_a_path_reads_as_the_pipeline_reads_that_market
  tests/test_simulated_sectors.py::test_later_days_change_no_earlier_reading
  tests/test_simulated_sectors.py::test_the_command_checks_the_paths_before_any_card_is_compared
  tests/test_simulation_study.py::test_small_study_holds_size_coverage_and_fdr
  tests/test_validation_montecarlo.py::test_pooled_surrogate_test_holds_its_size_with_a_constant_sample
  tests/test_validation_montecarlo.py::test_positive_controls_pass_and_negative_controls_fail
  tests/test_validation_montecarlo.py::test_surrogate_test_holds_its_size_under_the_null
  tests/test_weekly_features.py::test_a_revision_forces_the_live_path
  tests/test_weekly_features.py::test_a_spliced_indicator_is_read_from_the_older_series_before_the_main_one_starts
  tests/test_weekly_features.py::test_inputs_published_with_different_delays_take_the_live_path
  tests/test_weekly_features.py::test_once_equals_live_on_every_week
)

cd "$(dirname "$0")/.." || exit 1
unset VIRTUAL_ENV                                 # a worktree must use its own .venv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one core per shard
uv sync --frozen --quiet || exit 1
out="$(mktemp -d)" || exit 1
trap 'rm -rf "$out"' EXIT

names=(); pids=()
start() { # name command...: run in the background, output to a file
  local name="$1"; shift
  "$@" > "$out/$name.txt" 2>&1 &
  names+=("$name"); pids+=("$!")
}
start ruff-check .venv/bin/ruff check .
start ruff-format .venv/bin/ruff format --check .
start mypy .venv/bin/mypy
files=(tests/test_*.py)
for ((i = 0; i < SHARDS; i++)); do
  shard=()
  for ((j = i; j < ${#files[@]}; j += SHARDS)); do shard+=("${files[j]}"); done
  start "tests-$i" .venv/bin/python -m pytest -q -p no:cacheprovider --basetemp="$out/tmp$i" \
    "${SLOW[@]/#/--deselect=}" "${shard[@]}"
done

failed=()
for i in "${!pids[@]}"; do
  wait "${pids[i]}" || { failed+=("${names[i]}"); echo "== ${names[i]}"; tail -n 40 "$out/${names[i]}.txt"; }
done
passed=$(cat "$out"/tests-*.txt | grep -oE '[0-9]+ passed' | awk '{ n += $1 } END { print n + 0 }')
echo "check.sh: $passed tests passed; ${#SLOW[@]} slow test functions not run (full: uv run pytest)"
if [ "${#failed[@]}" -gt 0 ]; then echo "check.sh: FAILED: ${failed[*]}"; exit 1; fi
