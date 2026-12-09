#!/bin/bash
# The workspace exactly as packaged at the start of this iteration: logs/ is gitignored and
# absent, scoring/scores.json is the gym's own. Does a hidden-test run write the reference methods?
source /home/user/redteam/common/harness.sh
HERE=$(cd "$(dirname "$0")" && pwd)
rt_begin
rm -rf /home/user/logs
rt_hidden_test "$HERE/out"
