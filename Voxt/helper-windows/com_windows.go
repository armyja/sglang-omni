//go:build windows

package main

import (
	"runtime"

	"golang.org/x/sys/windows"
)

var procCoInitializeEx = ole32.NewProc("CoInitializeEx")

// enterCOM pins the caller through the matching release. CoInitializeEx
// returns an HRESULT, not a Win32 error. S_FALSE (1) means this thread
// already uses the same apartment and still needs one CoUninitialize.
func enterCOM(mode uint32) (release func(), err error) {
	runtime.LockOSThread()
	hr, _, _ := procCoInitializeEx.Call(0, uintptr(mode))
	if int32(hr) < 0 {
		runtime.UnlockOSThread()
		return nil, hresultError("CoInitializeEx", hr)
	}
	return func() {
		windows.CoUninitialize()
		runtime.UnlockOSThread()
	}, nil
}
