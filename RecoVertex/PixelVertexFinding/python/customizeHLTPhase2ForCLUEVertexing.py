import FWCore.ParameterSet.Config as cms

def customizeHLTPhase2ForCLUEVertexing(process, **clueParameters):
    """Replace the Phase-2 HLT pixel vertices with the ones from PixelVertexProducerCLUEAlpaka.

    The CLUE vertices are reconstructed from the same SoA tracks used to build hltPhase2PixelTracks,
    and converted to the legacy format under the same label, hltPhase2PixelVertices, so that the
    rest of the menu is unchanged. Any parameter of PixelVertexProducerCLUEAlpaka can be passed as a
    keyword argument, e.g.

        process = customizeHLTPhase2ForCLUEVertexing(process, mergeThreshold = 0.5)
    """
    if not hasattr(process, 'hltPhase2PixelVertices') or not hasattr(process, 'hltPhase2PixelTracks'):
        return process

    trackSoA = process.hltPhase2PixelTracks.trackSrc.value()

    from RecoVertex.PixelVertexFinding.pixelVertexProducerCLUEAlpaka_cfi import pixelVertexProducerCLUEAlpaka
    process.hltPhase2PixelVerticesCLUESoA = pixelVertexProducerCLUEAlpaka.clone(
        pixelTrackSrc = trackSoA,
        **clueParameters
    )

    # assigning to an existing label replaces the module in all the sequences and tasks
    process.hltPhase2PixelVertices = cms.EDProducer('PixelVertexProducerFromSoAAlpaka',
        TrackCollection = cms.InputTag('hltPhase2PixelTracks'),
        beamSpot = cms.InputTag('hltOnlineBeamSpot'),
        src = cms.InputTag('hltPhase2PixelVerticesCLUESoA')
    )

    process.HLTPhase2PixelVertexingSequence.insert(0, process.hltPhase2PixelVerticesCLUESoA)

    return process
