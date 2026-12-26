//go:build !windows || !voxt_amd

package omni

import "os/exec"

const radeonBuild = false

func isRadeonServer(string) bool                        { return false }
func radeonCommand(string, []string) (*exec.Cmd, error) { panic("Radeon runtime not built") }
