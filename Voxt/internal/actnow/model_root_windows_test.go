package actnow

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestModelRootJunction(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "storage")
	if err := os.Mkdir(target, 0700); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "model cache")
	if out, err := exec.Command("cmd.exe", "/d", "/c", "mklink", "/J", link, target).CombinedOutput(); err != nil {
		t.Fatalf("junction: %v: %s", err, out)
	}
	for _, path := range []string{link, target} {
		if got := modelRoot(path); got != target {
			t.Fatalf("modelRoot(%q) = %q, want %q", path, got, target)
		}
	}
}
