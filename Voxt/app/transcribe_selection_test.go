package main

import (
	"context"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// A selection must never turn a dictation shortcut into a dictionary edit.
func TestTranscribeRecordsWithSelection(t *testing.T) {
	for _, tc := range []struct {
		name, opts string
		hold, off  bool
	}{
		{"Mouse5 short term", helpertest.Opt("selection", "实时转录"), true, false},
		{"tap short term", helpertest.Opt("selection", "Voxt"), false, false},
		{"long selection", helpertest.Opt("selection", "Let's meet at the station after lunch tomorrow."), false, false},
		{"copy only", helpertest.Opt("copy-selection", "Voice"), false, false},
		{"no selection", "", true, false},
		{"dictionary off", helpertest.Opt("selection", "Voice"), true, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			set, keys, _ := fileSetup(t, "hello", &fakeChat{text: "Hello."})
			ev := script(t, hotkeyLine(0, "transcribe/0", proto.PhaseTrigger))
			if tc.hold {
				ev = script(t, hotkeyLine(0, "transcribe/0", proto.PhaseDown), hotkeyLine(1100, "transcribe/0", proto.PhaseUp))
			}
			a := newSessionApp(t, strings.TrimPrefix(tc.opts+","+ev, ","), func(s *settings.Settings) {
				set(s)
				s.Dictionary.Enabled = !tc.off
				if tc.hold {
					s.Features.Transcribe.Hotkeys = []settings.Hotkey{{Keys: "Mouse5", Trigger: settings.TriggerLong}}
				}
			}, keys)
			a.pump("recording or unexpected notice", func() bool { return a.sess.State == session.Recording || a.notice != nil })
			terms, err := a.lib.store.Dictionary().List(context.Background(), "")
			if err != nil || len(terms) != 0 || a.sess.Kind != store.KindTranscribe || a.sess.State != session.Recording {
				t.Fatalf("kind %s, state %s, dictionary entries %d, error %v", a.sess.Kind, a.sess.State, len(terms), err)
			}
		})
	}
}
