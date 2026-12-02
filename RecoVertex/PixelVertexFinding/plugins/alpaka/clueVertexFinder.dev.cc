// Primary vertex finding along z with CLUEstering.
//
// The pipeline is
//   1. track selection and loading into the workspace (z, sigma_z, weight)
//   2. CLUE clustering in 1D, with a density kernel that accounts for the z uncertainty of the
//      tracks, and the optional persistence-based merging of the clusters
//   3. conversion of the cluster indices to the conventions of the pixel vertex workspace
//   4. iterative rejection of the outlier tracks of each vertex, as in the legacy DivisiveVertexFinder
//   5. vertex fit, splitting and sorting, shared with the other pixel vertex finders

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <functional>

#include <alpaka/alpaka.hpp>

#include "DataFormats/TrackSoA/interface/TracksSoA.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/getDeviceCachingAllocator.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"
#include "RecoVertex/PixelVertexFinding/plugins/alpaka/PixelVertexWorkSpaceSoADeviceAlpaka.h"

#include "CLUEstering/CLUEstering.hpp"
#include "xtd/xtd.h"

#include "clueVertexFinder.h"
#include "fitVertices.h"
#include "sortByPt2.h"
#include "splitVertices.h"
#include "vertexFinder.h"

namespace ALPAKA_ACCELERATOR_NAMESPACE::clueVertexFinder {

  using namespace cms::alpakatools;
  using VtxSoAView = ::reco::ZVertexSoAView;
  using TrkSoAView = ::reco::ZVertexTracksSoAView;
  using WsSoAView = ::vertexFinder::PixelVertexWorkSpaceSoAView;

  namespace {

    // same values as the other pixel vertex finders
    constexpr float maxChi2ForFirstFit = 50.f;  // reject the tracks contributing more than this to the vertex chi2
    constexpr float maxChi2ForFinalFit = 5000.f;
    constexpr float maxChi2ForSplit = 9.f;  // split the vertices with a chi2/ndof above this

    // upper limit on the iterations of the outlier rejection, that usually converges in a few
    constexpr int maxCleaningIterations = 10;

    // the fit, splitting and sorting kernels mark the tracks not associated to any vertex with an index > 9990
    constexpr int32_t noVertex = 9999;

    // Forwards the allocations of CLUEstering to the CMSSW caching allocator
    class CachingAllocatorWrapper {
      using Allocator = CachingAllocator<Device, Queue>;
      std::reference_wrapper<Allocator> allocator_;
      Queue queue_;

    public:
      CachingAllocatorWrapper(Allocator& allocator, Queue& queue) : allocator_{allocator}, queue_{queue} {}

      void* allocate(std::size_t bytes, std::size_t /* alignment */) {
        return allocator_.get().allocate(bytes, queue_);
      }
      void deallocate(void* ptr) { allocator_.get().free(ptr); }
    };

    // Gaussian density kernel that uses the z uncertainty of both tracks:
    //   K(i, j) = exp(-dz^2 / (2 * (sigma_i^2 + sigma_j^2)))
    // i.e. the compatibility of the two tracks with a common origin. The track itself contributes 1.
    class TrackCompatibilityKernel {
    public:
      using value_type = float;

      explicit TrackCompatibilityKernel(float const* sigma) : sigma_{sigma} {}

      ALPAKA_FN_HOST_ACC float operator()(float dz, int i, int j) const {
        if (i == j)
          return 1.f;
        const float s2 = sigma_[i] * sigma_[i] + sigma_[j] * sigma_[j];
        return xtd::exp(-dz * dz / (2.f * s2));
      }

    private:
      float const* sigma_;
    };

    class InitKernel {
    public:
      ALPAKA_FN_ACC void operator()(Acc1D const& acc, VtxSoAView data, WsSoAView ws) const {
        if (once_per_grid(acc)) {
          data.nvFinal() = 0;
          ::vertexFinder::init(ws);
        }
      }
    };

    class LoadTracksKernel {
    public:
      ALPAKA_FN_ACC void operator()(Acc1D const& acc,
                                    ::reco::TrackSoAConstView tracks,
                                    TrkSoAView trkdata,
                                    WsSoAView ws,
                                    float* sigma,
                                    float* weight,
                                    ::pixelTrack::Quality minQuality,
                                    float ptMin,
                                    float ptMax,
                                    float maxTipSignificance,
                                    bool weightByPt2) const {
        for (auto idx : uniform_elements(acc, tracks.nTracks())) {
          trkdata[idx].idv() = -1;

          if (::reco::isTriplet(tracks, idx))
            continue;
          if (tracks[idx].quality() < minQuality)
            continue;

          if (maxTipSignificance > 0.f) {
            const float tip = ::reco::tip(tracks, idx);
            if (tip * tip > maxTipSignificance * maxTipSignificance * tracks[idx].covariance()(2))
              continue;
          }

          float pt = tracks[idx].pt();
          if (pt < ptMin)
            continue;
          pt = std::min(pt, ptMax);

          const float ezt2 = tracks[idx].covariance()(14);
          if (not(ezt2 > 0.f))
            continue;  // broken covariance

          const auto it = alpaka::atomicAdd(acc, &ws.ntrks(), 1u, alpaka::hierarchy::Blocks{});
          ws[it].itrk() = idx;
          ws[it].zt() = ::reco::zip(tracks, idx);
          ws[it].ezt2() = ezt2;
          ws[it].ptt2() = pt * pt;
          sigma[it] = alpaka::math::sqrt(acc, ezt2);
          weight[it] = weightByPt2 ? pt * pt : 1.f;
        }
      }
    };

    // CLUE marks the outliers with -1, the fit and sorting kernels expect an index > 9990.
    // The clusters beyond the capacity of the vertex collection are dropped.
    class FinalizeClustersKernel {
    public:
      ALPAKA_FN_ACC void operator()(Acc1D const& acc, WsSoAView ws, int32_t maxVertices) const {
        for (auto i : uniform_elements(acc, ws.ntrks())) {
          auto& iv = ws[i].iv();
          if (iv < 0 or iv >= maxVertices) {
            iv = noVertex;
          } else {
            alpaka::atomicMax(acc, &ws.nvIntermediate(), static_cast<uint32_t>(iv + 1), alpaka::hierarchy::Blocks{});
          }
        }
      }
    };

    // Iterative outlier rejection, as the Cluster1DCleaner of the legacy DivisiveVertexFinder: the z of
    // each vertex is the 1/sigma^2 weighted mean of its tracks, the tracks with a chi2 to it above
    // chi2Max are marked as not associated, and the procedure is repeated until no track is removed.
    // A track is removed only if its vertex keeps at least one track within the cut, so that no
    // vertex is left empty (the vertex fit requires at least one track per vertex).
    // The CLUE clusters can contain displaced tracks or tracks from nearby pileup vertices: without
    // this step they pull the weighted mean and the single chi2 cut of the vertex fit, applied to
    // the biased mean, does not remove them.
    // It runs in a single block, as it synchronises the threads across the vertices.
    class CleanOutliersKernel {
    public:
      ALPAKA_FN_ACC void operator()(
          Acc1D const& acc, VtxSoAView data, TrkSoAView trkdata, WsSoAView ws, float chi2Max, int maxIterations) const {
        const uint32_t nt = ws.ntrks();
        const uint32_t nv = ws.nvIntermediate();
        float const* __restrict__ zt = ws.zt().data();
        float const* __restrict__ ezt2 = ws.ezt2().data();
        int32_t* __restrict__ iv = ws.iv().data();
        // scratch space, overwritten by the vertex fit
        float* __restrict__ zv = data.zv().data();
        float* __restrict__ wv = data.wv().data();
        int32_t* __restrict__ nKept = trkdata.ndof().data();

        auto& removed = alpaka::declareSharedVar<int, __COUNTER__>(acc);

        for (int iteration = 0; iteration < maxIterations; ++iteration) {
          for (auto i : uniform_elements(acc, nv)) {
            zv[i] = 0.f;
            wv[i] = 0.f;
            nKept[i] = 0;
          }
          if (once_per_block(acc))
            removed = 0;
          alpaka::syncBlockThreads(acc);

          for (auto i : uniform_elements(acc, nt)) {
            if (iv[i] > 9990)
              continue;
            const float w = 1.f / ezt2[i];
            alpaka::atomicAdd(acc, &zv[iv[i]], zt[i] * w, alpaka::hierarchy::Threads{});
            alpaka::atomicAdd(acc, &wv[iv[i]], w, alpaka::hierarchy::Threads{});
          }
          alpaka::syncBlockThreads(acc);

          for (auto i : uniform_elements(acc, nv)) {
            if (wv[i] > 0.f)
              zv[i] /= wv[i];
          }
          alpaka::syncBlockThreads(acc);

          for (auto i : uniform_elements(acc, nt)) {
            if (iv[i] > 9990)
              continue;
            const float dz = zv[iv[i]] - zt[i];
            if (dz * dz <= chi2Max * ezt2[i])
              alpaka::atomicAdd(acc, &nKept[iv[i]], 1, alpaka::hierarchy::Threads{});
          }
          alpaka::syncBlockThreads(acc);

          for (auto i : uniform_elements(acc, nt)) {
            if (iv[i] > 9990)
              continue;
            const float dz = zv[iv[i]] - zt[i];
            if (dz * dz > chi2Max * ezt2[i] and nKept[iv[i]] > 0) {
              iv[i] = noVertex;
              alpaka::atomicExch(acc, &removed, 1, alpaka::hierarchy::Threads{});
            }
          }
          alpaka::syncBlockThreads(acc);

          // the same value for all the threads of the block
          const bool done = (removed == 0);
          alpaka::syncBlockThreads(acc);
          if (done)
            break;
        }
      }
    };

  }  // namespace

  reco::ZVertexSoACollection Algo::makeAsync(Queue& queue, ::reco::TrackSoAConstView const& tracks) const {
    const int32_t maxTracks = tracks.metadata().size();

    reco::ZVertexSoACollection vertices(queue, params_.maxVertices, maxTracks);
    vertices.zeroInitialise(queue);
    auto data = vertices.view().zvertex();
    auto trkdata = vertices.view().zvertexTracks();

    ::ALPAKA_ACCELERATOR_NAMESPACE::vertexFinder::PixelVertexWorkSpaceSoADevice workspace(queue, maxTracks);
    auto ws = workspace.view();
    auto sigma = make_device_buffer<float[]>(queue, maxTracks);
    auto weight = make_device_buffer<float[]>(queue, maxTracks);

    alpaka::exec<Acc1D>(queue, make_workdiv<Acc1D>(1, 1), InitKernel{}, data, ws);

    constexpr uint32_t blockSize = 128;
    const auto tracksWorkDiv = make_workdiv<Acc1D>(divide_up_by(maxTracks, blockSize), blockSize);
    alpaka::exec<Acc1D>(queue,
                        tracksWorkDiv,
                        LoadTracksKernel{},
                        tracks,
                        trkdata,
                        ws,
                        sigma.data(),
                        weight.data(),
                        params_.minQuality,
                        params_.ptMin,
                        params_.ptMax,
                        params_.maxTipSignificance,
                        params_.weightByPt2);

    // CLUEstering needs the number of points on the host
    auto nTracksHost = make_host_buffer<uint32_t>(queue);
    alpaka::memcpy(queue, nTracksHost, make_device_view(queue, ws.ntrks()));
    alpaka::wait(queue);
    const int32_t nTracks = *nTracksHost;

    if (nTracks > 0) {
      auto allocator = CachingAllocatorWrapper(getDeviceCachingAllocator<Device, Queue>(alpaka::getDev(queue)), queue);

      clue::PointsDevice<1, float> points(
          queue, nTracks, ws.zt().data(), weight.data(), ws.iv().data(), allocator);

      clue::Clusterer<1, float, CachingAllocatorWrapper> clusterer(
          allocator, params_.densityRadius, params_.minDensity, params_.outlierDistance, params_.seedDistance);
      if (params_.mergeThreshold > 0.f)
        clusterer.setMergeThreshold(params_.mergeThreshold);

      clusterer.make_clusters(
          queue, points, clue::EuclideanMetric<1, float>{}, TrackCompatibilityKernel{sigma.data()});

      const auto wsWorkDiv = make_workdiv<Acc1D>(divide_up_by(nTracks, blockSize), blockSize);
      alpaka::exec<Acc1D>(queue, wsWorkDiv, FinalizeClustersKernel{}, ws, params_.maxVertices);
    }

    // a single block, as the fit and sorting synchronise the threads across the vertices
    const auto fitWorkDiv = make_workdiv<Acc1D>(1, 1024 - 128);
    // one block per vertex
    const auto splitWorkDiv = make_workdiv<Acc1D>(1024, 128);

    using namespace ::ALPAKA_ACCELERATOR_NAMESPACE::vertexFinder;
    if (params_.maxChi2ForOutliers > 0.f)
      alpaka::exec<Acc1D>(queue,
                          fitWorkDiv,
                          CleanOutliersKernel{},
                          data,
                          trkdata,
                          ws,
                          params_.maxChi2ForOutliers,
                          maxCleaningIterations);
    alpaka::exec<Acc1D>(queue, fitWorkDiv, FitVerticesKernel{}, data, trkdata, ws, maxChi2ForFirstFit);
    if (params_.doSplitting) {
      alpaka::exec<Acc1D>(queue, splitWorkDiv, SplitVerticesKernel{}, data, trkdata, ws, maxChi2ForSplit);
      alpaka::exec<Acc1D>(queue, fitWorkDiv, FitVerticesKernel{}, data, trkdata, ws, maxChi2ForFinalFit);
    }
    alpaka::exec<Acc1D>(queue, fitWorkDiv, SortByPt2Kernel{}, data, trkdata, ws);

    return vertices;
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE::clueVertexFinder
