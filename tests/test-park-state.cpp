// dual-buffer fork: the text helpers of the runtime state check after an unpark (src/llama-park-state.h, DECISIONS.md 55)

#include "../src/llama-park-state.h"

#include <cstdio>
#include <string>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        n_fail++;
    }
}

static void check_eq(const std::string & got, const std::string & want, const char * what) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s: got '%s', want '%s'\n", what, got.c_str(), want.c_str());
        n_fail++;
    }
}

int main() {
    // amdgpu pp_dpm_sclk / pp_dpm_mclk: the current level
    check_eq(llama_state_star_line("0: 500Mhz \n1: 1800Mhz *\n2: 2424Mhz \n", false), "1: 1800Mhz", "sclk level");
    check_eq(llama_state_star_line("0: 96Mhz *\n1: 1000Mhz \n", false), "0: 96Mhz", "mclk first level");
    check_eq(llama_state_star_line("0: 500Mhz \n1: 1800Mhz \n", false), "", "no current level");

    // pp_power_profile_mode: the active profile (RDNA table, and the older one-line form)
    const std::string navi =
        "PROFILE_INDEX(NAME) CLOCK_TYPE(NAME) FPS MinActiveFreqType MinActiveFreq\n"
        " 0 BOOTUP_DEFAULT :\n"
        "                    0(       GFXCLK)       0       5       1       0       4     800\n"
        " 5 COMPUTE*:\n"
        "                    0(       GFXCLK)       0       5       1       0       4     800\n";
    check_eq(llama_state_star_line(navi, true), "COMPUTE", "navi active profile");
    const std::string navi_boot = " 0 BOOTUP_DEFAULT*:\n 5 COMPUTE :\n";
    check_eq(llama_state_star_line(navi_boot, true), "BOOTUP_DEFAULT", "navi bootup profile");
    check_eq(llama_state_star_line("NUM        MODE_NAME\n  0   BOOTUP_DEFAULT:\n  1   3D_FULL_SCREEN *:\n", true), "3D_FULL_SCREEN", "older form");

    // the backend state string
    const auto kv = llama_state_parse("streams=1;pool_mib=12.5;n_graph_replay=40;bad;=x", "ROCm0.");
    check(kv.size() == 3, "parse: three pairs");
    check(kv.size() == 3 && kv[0].first == "ROCm0.streams" && kv[0].second == "1", "parse: prefix and value");
    check(kv.size() == 3 && kv[2].first == "ROCm0.n_graph_replay" && kv[2].second == "40", "parse: a count");

    // the KFD topology
    unsigned long long v = 0;
    const std::string props = "cpu_cores_count 0\nsimd_count 80\nlocation_id 34304\ndomain 0\ndrm_render_minor 129\n";
    check(llama_state_prop(props, "location_id", v) && v == 34304, "prop location_id");
    check(llama_state_prop(props, "domain", v) && v == 0, "prop domain");
    check(!llama_state_prop(props, "location", v), "prop: no prefix match");
    unsigned dom = 9, loc = 0;
    check(llama_state_pci_location("0000:86:00.0", dom, loc) && dom == 0 && loc == 34304, "pci location 86:00.0");
    check(llama_state_pci_location("0001:03:01.2", dom, loc) && dom == 1 && loc == ((3u << 8) | (1u << 3) | 2u), "pci location 03:01.2");
    check(!llama_state_pci_location("Vulkan0", dom, loc), "pci location of a name");

    // the differences against the reference
    const llama_state_kv ref = { { "ms_per_graph", "29.30" }, { "gpu.profile", "COMPUTE" }, { "kfd.processes", "1" } };
    const llama_state_kv cur = { { "ms_per_graph", "513.90" }, { "gpu.profile", "COMPUTE" }, { "cpu.runnable", "3" } };
    int n = 0;
    check_eq(llama_state_diff(ref, cur, &n), "ms_per_graph: 29.30 -> 513.90; cpu.runnable: - -> 3; kfd.processes: 1 -> -", "diff");
    check(n == 3, "diff count");
    check_eq(llama_state_diff(ref, ref, &n), "", "no diff");
    check(n == 0, "no diff count");
    // the KFD runlist: two processes of 5 compute queues on a GPU whose KFD has 8 hardware queues
    check_eq(llama_state_runlist(10, 8, 2), "10 compute queues of 2 processes on the GPU, the KFD has 8 hardware queues for them", "runlist oversubscribed");
    check_eq(llama_state_runlist(8, 8, 2), "", "runlist full but fits");
    check_eq(llama_state_runlist(10, 0, 2), "", "runlist slots unknown");
    check_eq(llama_state_join({ { "a", "1" }, { "b", "x y" } }), "a=1, b=x y", "join");

    if (n_fail == 0) {
        printf("test-park-state: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
