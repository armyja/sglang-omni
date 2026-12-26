//go:build voxt_amd

package omni

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

func TestRadeonRuntime(t *testing.T) {
	dir := t.TempDir()
	script := filepath.Join(dir, "omni", "bin", "service.py")
	if err := os.MkdirAll(filepath.Dir(script), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(script, nil, 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv(EnvRuntime, "")
	if path, err := Locate(filepath.Join(dir, "Voxt.exe")); err != nil || path != script {
		t.Fatalf("Locate = %q, %v", path, err)
	}
	if _, err := radeonCommand(script, nil); err == nil {
		t.Fatal("missing config accepted")
	}
	python := filepath.Join(dir, "python.exe")
	b, err := json.Marshal(map[string]string{"python": python})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(filepath.Dir(script), "runtime.json"), b, 0600); err != nil {
		t.Fatal(err)
	}
	cmd, err := radeonCommand(script, []string{"--supervised"})
	if err != nil || cmd.Path != python || cmd.Dir != filepath.Dir(script) || cmd.Args[len(cmd.Args)-1] != "--supervised" {
		t.Fatalf("interpreter command: %v, %v", cmd, err)
	}
	m, ok := models.Lookup(ASRAccurate)
	if !ok || m.Draft != models.ASRAccurateDraft || m.DraftOptIn || len(m.Alternatives) != 0 || len(m.Needs) != 1 || m.Needs[0] != VADSilero {
		t.Fatalf("unexpected Radeon model dependencies: %+v", m)
	}
}
