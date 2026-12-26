//go:build windows

package main

import (
	"runtime"
	"strings"
	"testing"

	"golang.org/x/sys/windows"
)

func TestCOMNestedAudio(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	calls := 0
	err := runOutputCOM(func() {
		id := windows.GetCurrentThreadId()
		for range 32 {
			if err := runOutputCOM(func() {
				runtime.Gosched()
				if windows.GetCurrentThreadId() != id {
					t.Fatal("COM action migrated to another thread")
				}
				calls++
			}); err != nil {
				t.Errorf("same apartment must accept S_FALSE: %v", err)
				break
			}
		}
	})
	if err != nil || calls != 32 {
		t.Fatalf("nested audio COM calls %d, outer error %v", calls, err)
	}
	// Even one missing CoUninitialize leaves this thread in the MTA.
	if err := runShellCOM(func() {}); err != nil {
		t.Fatalf("apartment leaked: %v", err)
	}
}

func TestCOMApartmentConflict(t *testing.T) {
	err := runShellCOM(func() {
		conflict := runOutputCOM(func() { t.Fatal("ran an MTA action on an STA") })
		if conflict == nil || !strings.Contains(conflict.Error(), "0x80010106") {
			t.Fatalf("want RPC_E_CHANGED_MODE, got %v", conflict)
		}
		if err := runShellCOM(func() {}); err != nil {
			t.Fatalf("outer STA broken after failed initialization: %v", err)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
}
