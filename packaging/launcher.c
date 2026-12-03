/*
 * Lippy.app launcher: embeds the python.org CPython 3.12 framework and runs
 * `lippy.app` (or packaging/selftest.py with --lippy-selftest) as __main__.
 *
 * Why embed instead of exec'ing python: macOS privacy (TCC) attributes Camera,
 * Accessibility and Input Monitoring to the code signature of the *process image*.
 * A shell-script launcher is attributed to /bin/bash, and the framework's
 * bin/python3.12 re-execs into Python.framework/Resources/Python.app (bundle id
 * org.python.python). Linking libpython into this binary keeps the process image
 * = Lippy.app/Contents/MacOS/Lippy, so TCC sees "Lippy" (dev.lippy.Lippy).
 *
 * Two modes, picked at run time:
 *
 * Release (tools/build_release.sh): Contents/Resources/app/lippy_bundle.json exists.
 *   Everything is inside the bundle: libpython in Contents/Frameworks (linked via
 *   @executable_path), PYTHONHOME = Contents/Resources/python (stdlib + site-packages),
 *   code in Contents/Resources/app. PYTHON* env vars and the user site dir are ignored,
 *   no bytecode is written (the signed bundle must not change), cwd is the user data dir
 *   and SSL_CERT_FILE points at the bundled certifi CA file.
 *   `Lippy script.py ...` / `Lippy -c ...` / `Lippy -m mod` behave like python, so
 *   subprocess.run([sys.executable, "tools/calibrate.py"]) works inside the app too.
 *
 * Dev (tools/build_app.sh): repo location from LIPPY_REPO, else the value baked in at
 *   build time. The venv is used by pointing sys.executable at <repo>/.venv/bin/python3,
 *   which makes CPython's getpath find <repo>/.venv/pyvenv.cfg (exactly as running the
 *   venv python would).
 *
 * stdout/stderr go to ~/Library/Logs/Lippy/lippy.log unless stdout is a terminal
 * (handy for --lippy-selftest) or LIPPY_LOG_STDOUT=1.
 */
#include <Python.h>

#include <errno.h>
#include <mach-o/dyld.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef LIPPY_REPO_DEFAULT
#define LIPPY_REPO_DEFAULT ""   /* release builds: everything is found relative to the bundle */
#endif

#define LOG_MAX_BYTES (5L * 1024 * 1024)

static void mkdirs(const char *path) {
    char buf[PATH_MAX];
    snprintf(buf, sizeof buf, "%s", path);
    for (char *p = buf + 1; *p; p++) {
        if (*p == '/') { *p = 0; mkdir(buf, 0755); *p = '/'; }
    }
    mkdir(buf, 0755);
}

static void redirect_output(void) {
    const char *force = getenv("LIPPY_LOG_STDOUT");
    if (isatty(STDOUT_FILENO) || (force && strcmp(force, "1") == 0)) return;
    const char *home = getenv("HOME");
    if (!home) return;
    char dir[PATH_MAX], log[PATH_MAX], old[PATH_MAX];
    snprintf(dir, sizeof dir, "%s/Library/Logs/Lippy", home);
    snprintf(log, sizeof log, "%s/lippy.log", dir);
    snprintf(old, sizeof old, "%s/lippy.log.1", dir);
    mkdirs(dir);
    struct stat st;
    if (stat(log, &st) == 0 && st.st_size > LOG_MAX_BYTES) rename(log, old);  /* keep one old log */
    int fd = open(log, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) return;
    dup2(fd, STDOUT_FILENO);
    dup2(fd, STDERR_FILENO);
    close(fd);
    time_t now = time(NULL);
    char ts[64];
    strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&now));
    fprintf(stderr, "\n===== Lippy launch %s (pid %d) =====\n", ts, getpid());
    fflush(stderr);
}

static int is_file(const char *p) {
    struct stat st;
    return stat(p, &st) == 0 && S_ISREG(st.st_mode);
}

/* argv[1] looks like a python command line: a script, -c, -m or another interpreter flag. */
static int python_mode(int argc, char **argv) {
    if (argc < 2) return 0;
    const char *a = argv[1];
    size_t n = strlen(a);
    if (n > 3 && strcmp(a + n - 3, ".py") == 0) return 1;
    return a[0] == '-' && a[1] && a[1] != '-' && strncmp(a, "-psn_", 5) != 0;
}

static int fail(PyStatus status, PyConfig *config) {
    PyConfig_Clear(config);
    if (PyStatus_IsExit(status)) return status.exitcode;
    Py_ExitStatusException(status);  /* prints and exits */
    return 1;
}

static PyStatus set_str(PyConfig *config, wchar_t **field, const char *value) {
    return PyConfig_SetBytesString(config, field, value);
}

/* Release mode: run from the bundle. Returns the process exit code. */
static int run_release(const char *contents, const char *exe, int argc, char **argv) {
    char home[PATH_MAX], app[PATH_MAX], selftest[PATH_MAX], certs[PATH_MAX], data[PATH_MAX];
    snprintf(home, sizeof home, "%s/Resources/python", contents);
    snprintf(app, sizeof app, "%s/Resources/app", contents);
    snprintf(selftest, sizeof selftest, "%s/packaging/selftest.py", app);
    snprintf(certs, sizeof certs, "%s/lib/python3.12/site-packages/certifi/cacert.pem", home);

    int pymode = python_mode(argc, argv);
    if (!pymode) redirect_output();

    const char *home_env = getenv("HOME");
    const char *data_env = getenv("LIPPY_DATA_DIR");
    if (data_env && *data_env) snprintf(data, sizeof data, "%s", data_env);
    else snprintf(data, sizeof data, "%s/Library/Application Support/Lippy", home_env ? home_env : "/tmp");
    if (!pymode) {
        mkdirs(data);
        chmod(data, 0700);
        if (chdir(data) != 0) chdir("/");    /* never the bundle: it is read-only and signed */
    }
    setenv("LIPPY_APP_BUNDLE", "1", 1);
    unsetenv("LIPPY_REPO");
    if (!getenv("PATH")) setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin", 1);
    /* python.org's OpenSSL looks for certs inside /Library/Frameworks/Python.framework. */
    if (!getenv("SSL_CERT_FILE") && is_file(certs)) setenv("SSL_CERT_FILE", certs, 1);
    unsetenv("PYTHONHOME");
    unsetenv("PYTHONPATH");
    unsetenv("__PYVENV_LAUNCHER__");

    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.use_environment = 0;         /* ignore PYTHON* from the user's shell */
    config.user_site_directory = 0;     /* no ~/Library/Python/3.12 packages */
    config.write_bytecode = 0;          /* .pyc are precompiled; the bundle must stay untouched */
    config.install_signal_handlers = 1;
    config.buffered_stdio = 0;

    if (PyStatus_Exception(status = set_str(&config, &config.home, home))) return fail(status, &config);
    if (PyStatus_Exception(status = set_str(&config, &config.executable, exe))) return fail(status, &config);
    if (PyStatus_Exception(status = set_str(&config, &config.program_name, exe))) return fail(status, &config);
    /* Resources/app reaches sys.path through site-packages/lippy-app.pth (packaging/bundle.py). */

    if (pymode) {
        config.parse_argv = 1;          /* a python command line: let CPython parse it */
        status = PyConfig_SetBytesArgv(&config, argc, argv);
        if (PyStatus_Exception(status)) return fail(status, &config);
    } else {
        int selftest_mode = 0, nargs = 0;
        char **args = calloc((size_t)argc + 1, sizeof(char *));
        args[nargs++] = argv[0];
        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--lippy-selftest") == 0) { selftest_mode = 1; continue; }
            if (strncmp(argv[i], "-psn_", 5) == 0) continue;
            args[nargs++] = argv[i];
        }
        config.parse_argv = 0;
        status = PyConfig_SetBytesArgv(&config, nargs, args);
        free(args);
        if (PyStatus_Exception(status)) return fail(status, &config);
        if (selftest_mode) status = set_str(&config, &config.run_filename, selftest);
        else status = PyConfig_SetString(&config, &config.run_module, L"lippy.app");
        if (PyStatus_Exception(status)) return fail(status, &config);
    }
    status = Py_InitializeFromConfig(&config);
    if (PyStatus_Exception(status)) return fail(status, &config);
    PyConfig_Clear(&config);
    return Py_RunMain();
}

int main(int argc, char **argv) {
    /* Release bundle? <exe>/../../Contents/Resources/app/lippy_bundle.json */
    char exe_raw[PATH_MAX], exe[PATH_MAX], contents[PATH_MAX], marker[PATH_MAX];
    uint32_t sz = sizeof exe_raw;
    if (_NSGetExecutablePath(exe_raw, &sz) == 0 && realpath(exe_raw, exe)) {
        snprintf(contents, sizeof contents, "%s", exe);
        for (int up = 0; up < 2; up++) {           /* .../Contents/MacOS/Lippy -> .../Contents */
            char *slash = strrchr(contents, '/');
            if (slash) *slash = 0;
        }
        snprintf(marker, sizeof marker, "%s/Resources/app/lippy_bundle.json", contents);
        if (is_file(marker)) return run_release(contents, exe, argc, argv);
    }

    redirect_output();

    const char *repo = getenv("LIPPY_REPO");
    if (!repo || !*repo) repo = LIPPY_REPO_DEFAULT;
    if (!*repo) {
        fprintf(stderr, "Lippy: no bundled Python (Contents/Resources/app missing) and no LIPPY_REPO\n");
        return 2;
    }
    char venv_python[PATH_MAX], selftest[PATH_MAX];
    snprintf(venv_python, sizeof venv_python, "%s/.venv/bin/python3", repo);
    snprintf(selftest, sizeof selftest, "%s/packaging/selftest.py", repo);
    if (access(venv_python, X_OK) != 0) {
        fprintf(stderr, "Lippy: no venv python at %s (set LIPPY_REPO to the repo path)\n", venv_python);
        return 2;
    }
    if (chdir(repo) != 0) {
        fprintf(stderr, "Lippy: cannot chdir to %s: %s\n", repo, strerror(errno));
        return 2;
    }
    setenv("LIPPY_REPO", repo, 1);
    setenv("LIPPY_APP_BUNDLE", "1", 1);
    /* Finder-launched apps get a minimal PATH; osascript etc. live in /usr/bin. */
    if (!getenv("PATH")) setenv("PATH", "/usr/bin:/bin:/usr/sbin:/sbin", 1);
    /* Don't let a stray shell PYTHONHOME/PYTHONPATH break the venv. */
    unsetenv("PYTHONHOME");
    unsetenv("PYTHONPATH");
    unsetenv("__PYVENV_LAUNCHER__");

    /* Strip launcher-only flags; pass everything else through as sys.argv[1:]. */
    int selftest_mode = 0;
    char **args = calloc((size_t)argc + 1, sizeof(char *));
    int nargs = 0;
    args[nargs++] = argv[0];
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--lippy-selftest") == 0) { selftest_mode = 1; continue; }
        if (strncmp(argv[i], "-psn_", 5) == 0) continue;  /* legacy Finder process serial number */
        args[nargs++] = argv[i];
    }

    PyStatus status;
    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    config.parse_argv = 0;          /* our args belong to lippy.app, not the interpreter */
    config.install_signal_handlers = 1;
    config.buffered_stdio = 0;      /* log lines appear immediately */

    status = PyConfig_SetBytesString(&config, &config.executable, venv_python);
    if (PyStatus_Exception(status)) return fail(status, &config);
    status = PyConfig_SetBytesString(&config, &config.program_name, venv_python);
    if (PyStatus_Exception(status)) return fail(status, &config);
    /* Repo on sys.path (like PYTHONPATH=<repo>, without leaking it to child processes). */
    status = PyConfig_SetBytesString(&config, &config.pythonpath_env, repo);
    if (PyStatus_Exception(status)) return fail(status, &config);
    status = PyConfig_SetBytesArgv(&config, nargs, args);
    if (PyStatus_Exception(status)) return fail(status, &config);
    if (selftest_mode) {
        status = PyConfig_SetBytesString(&config, &config.run_filename, selftest);
    } else {
        status = PyConfig_SetString(&config, &config.run_module, L"lippy.app");
    }
    if (PyStatus_Exception(status)) return fail(status, &config);

    status = Py_InitializeFromConfig(&config);
    if (PyStatus_Exception(status)) return fail(status, &config);
    PyConfig_Clear(&config);
    free(args);
    return Py_RunMain();
}
