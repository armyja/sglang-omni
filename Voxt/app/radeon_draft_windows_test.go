//go:build voxt_amd

package main

import (
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
)

// Exercise the switch on the actual Radeon card, including a previously
// cached draft and a second use after the explicit setting has been saved.
func TestRadeonDraftSwitch(t *testing.T) {
	a, _, tt := newTestApp(t)
	tt.SetSize(windowWidth, 1600)
	seedModels(t, a, models.ASRAccurate, models.ASRAccurateDraft, models.VADSilero)
	a.navigate(modelsPath)
	frames(tt)
	const sw = "Faster transcription for Qwen3-ASR 1.7B (8bit)"
	drain := queuePosts(a)
	if !has(tt, "Speed-up model") || a.omniDraft(models.ASRAccurate) == "" {
		t.Fatal("the installed draft must be visible and initially on")
	}
	for _, on := range []bool{false, true, false} {
		scrollSettingsToText(tt, sw)
		clickControl(t, tt, sw)
		drain()
		frames(tt)
		got, set := a.settings.Get().Models.Faster[models.ASRAccurate]
		dir := a.models.Dir(models.ASRAccurateDraft)
		if !set || got != on || dir == "" || (a.omniDraft(models.ASRAccurate) == dir) != on {
			t.Fatalf("switch %t, saved %t/%t, selected %q", on, got, set, a.omniDraft(models.ASRAccurate))
		}
	}
}
