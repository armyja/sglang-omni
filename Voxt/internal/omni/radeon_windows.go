//go:build voxt_amd

package omni

import (
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
)

const radeonBuild = true

func isRadeonServer(path string) bool { return filepath.Base(path) == "service.py" }

// Start the interpreter itself. Voxt owns its pipes, PID and lifetime, including
// cancellation during a slow first load. No shell or extra launcher is involved.
func radeonCommand(script string, args []string) (*exec.Cmd, error) {
	dir := filepath.Dir(script)
	b, err := os.ReadFile(filepath.Join(dir, "runtime.json"))
	if err != nil {
		return nil, err
	}
	var c struct{ Python string }
	if json.Unmarshal(b, &c) != nil || !filepath.IsAbs(c.Python) {
		return nil, errors.New("expected an absolute Python executable in runtime.json")
	}
	cmd := exec.Command(c.Python, append([]string{"-I", "-B", "-u", "-X", "utf8", script}, args...)...)
	cmd.Dir = dir
	return cmd, nil
}
