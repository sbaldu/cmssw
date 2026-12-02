#ifndef RecoVertex_PixelVertexFinding_plugins_alpaka_clueVertexFinder_h
#define RecoVertex_PixelVertexFinding_plugins_alpaka_clueVertexFinder_h

#include <cstdint>

#include "DataFormats/TrackSoA/interface/TracksSoA.h"
#include "DataFormats/TrackSoA/interface/TrackDefinitions.h"
#include "DataFormats/VertexSoA/interface/alpaka/ZVertexSoACollection.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::clueVertexFinder {

  // Configuration of the CLUE-based vertex finder
  struct Parameters {
    // track selection
    ::pixelTrack::Quality minQuality;  // minimum quality of the tracks used for vertexing
    float ptMin;                       // tracks below this pT are not used
    float ptMax;                       // the pT of the tracks is clamped to this value
    float maxTipSignificance;          // tracks with a larger |tip|/sigma(tip) are not used, <= 0 disables the cut
    bool weightByPt2;                  // weight the tracks by pT^2 in the density, instead of 1

    // CLUE parameters, distances along z in cm
    float densityRadius;    // radius used to compute the local density
    float minDensity;       // minimum density for a track to be promoted to seed
    float outlierDistance;  // tracks farther than this from a higher density track are outliers
    float seedDistance;     // minimum distance to a higher density track for a track to be promoted to seed
    float mergeThreshold;   // persistence-based merging of the clusters, in (0, 1]; <= 0 disables it

    // vertex fit and splitting
    float maxChi2ForOutliers;  // iterative rejection of the tracks with a larger chi2 to their vertex; <= 0 disables it
    bool doSplitting;
    int maxVertices;
  };

  class Algo {
  public:
    explicit Algo(Parameters const& params) : params_(params) {}

    reco::ZVertexSoACollection makeAsync(Queue& queue, ::reco::TrackSoAConstView const& tracks) const;

  private:
    Parameters params_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::clueVertexFinder

#endif  // RecoVertex_PixelVertexFinding_plugins_alpaka_clueVertexFinder_h
