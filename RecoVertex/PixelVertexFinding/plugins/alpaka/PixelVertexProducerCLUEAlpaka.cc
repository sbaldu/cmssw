#include <string>

#include <alpaka/alpaka.hpp>

#include "DataFormats/TrackSoA/interface/TrackDefinitions.h"
#include "DataFormats/TrackSoA/interface/alpaka/TracksSoACollection.h"
#include "DataFormats/VertexSoA/interface/alpaka/ZVertexSoACollection.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/EDMException.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDGetToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EDPutToken.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/Event.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/EventSetup.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/MakerMacros.h"
#include "HeterogeneousCore/AlpakaCore/interface/alpaka/global/EDProducer.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"

#include "clueVertexFinder.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  // Pixel vertices along z from CLUEstering, in the same format as PixelVertexProducerAlpaka
  class PixelVertexProducerCLUEAlpaka : public global::EDProducer<> {
  public:
    explicit PixelVertexProducerCLUEAlpaka(edm::ParameterSet const& config)
        : EDProducer(config),
          algo_(makeParameters(config)),
          tracksToken_(consumes(config.getParameter<edm::InputTag>("pixelTrackSrc"))),
          verticesToken_(produces()) {}

    static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
      edm::ParameterSetDescription desc;
      desc.add<edm::InputTag>("pixelTrackSrc", edm::InputTag("pixelTracksAlpaka"));

      desc.add<std::string>("minQuality", "tight")
          ->setComment("Minimum quality of the tracks used for vertexing");
      desc.add<double>("PtMin", 1.0)->setComment("Tracks below this pT [GeV] are not used");
      desc.add<double>("PtMax", 75.)->setComment("The pT of the tracks is clamped to this value [GeV]");
      desc.add<double>("maxTipSignificance", 4.)
          ->setComment("Tracks with a larger |tip|/sigma(tip) are not used, <= 0 disables the cut");
      desc.add<bool>("weightByPt2", false)
          ->setComment("Weight the tracks by pT^2 in the density, instead of 1");

      desc.add<double>("densityRadius", 0.07)->setComment("Radius used to compute the local density [cm]");
      desc.add<double>("minDensity", 2.)->setComment("Minimum density for a track to be promoted to seed");
      desc.add<double>("outlierDistance", 0.07)
          ->setComment("Tracks farther than this from any higher density track are outliers [cm]");
      desc.add<double>("seedDistance", 0.07)
          ->setComment("Minimum distance from any higher density track for a track to be promoted to seed [cm]");
      desc.add<double>("mergeThreshold", -1.)
          ->setComment(
              "Merge two clusters when the density saddle between them is above this fraction of the lower peak, "
              "in (0, 1]; <= 0 disables the merging");

      desc.add<double>("maxChi2ForOutliers", 25.)
          ->setComment(
              "Before the vertex fit, iteratively remove from each vertex the tracks with a chi2 to its weighted mean "
              "above this value (25 = 5 sigma, as the legacy DivisiveVertexFinder); <= 0 disables it");
      desc.add<bool>("doSplitting", true);
      desc.add<int>("maxVertices", 512);

      descriptions.addWithDefaultLabel(desc);
    }

    void produce(edm::StreamID, device::Event& event, device::EventSetup const&) const override {
      auto const& tracks = event.get(tracksToken_);
      event.emplace(verticesToken_, algo_.makeAsync(event.queue(), tracks.view().tracks()));
    }

  private:
    static clueVertexFinder::Parameters makeParameters(edm::ParameterSet const& config) {
      clueVertexFinder::Parameters params;

      const auto quality = config.getParameter<std::string>("minQuality");
      params.minQuality = ::pixelTrack::qualityByName(quality);
      if (params.minQuality == ::pixelTrack::Quality::notQuality)
        throw edm::Exception(edm::errors::Configuration) << quality << " is not a pixelTrack::Quality";

      params.ptMin = config.getParameter<double>("PtMin");
      params.ptMax = config.getParameter<double>("PtMax");
      params.maxTipSignificance = config.getParameter<double>("maxTipSignificance");
      params.weightByPt2 = config.getParameter<bool>("weightByPt2");

      params.densityRadius = config.getParameter<double>("densityRadius");
      params.minDensity = config.getParameter<double>("minDensity");
      params.outlierDistance = config.getParameter<double>("outlierDistance");
      params.seedDistance = config.getParameter<double>("seedDistance");
      params.mergeThreshold = config.getParameter<double>("mergeThreshold");
      if (params.mergeThreshold > 1.f)
        throw edm::Exception(edm::errors::Configuration)
            << "mergeThreshold must be in (0, 1], or <= 0 to disable the merging";

      params.maxChi2ForOutliers = config.getParameter<double>("maxChi2ForOutliers");
      params.doSplitting = config.getParameter<bool>("doSplitting");
      params.maxVertices = config.getParameter<int>("maxVertices");
      return params;
    }

    const clueVertexFinder::Algo algo_;
    const device::EDGetToken<reco::TracksSoACollection> tracksToken_;
    const device::EDPutToken<reco::ZVertexSoACollection> verticesToken_;
  };

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE

DEFINE_FWK_ALPAKA_MODULE(PixelVertexProducerCLUEAlpaka);
