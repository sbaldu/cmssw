#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

#include <alpaka/alpaka.hpp>

#include "HeterogeneousCore/AlpakaInterface/interface/AllocatorPolicy.h"
#include "HeterogeneousCore/AlpakaInterface/interface/CachingAllocator.h"
#include "HeterogeneousCore/AlpakaInterface/interface/config.h"
#include "HeterogeneousCore/AlpakaInterface/interface/getDeviceCachingAllocator.h"
#include "HeterogeneousCore/AlpakaInterface/interface/memory.h"
#include "HeterogeneousCore/AlpakaInterface/interface/workdivision.h"

#include "HGCalCLUEsteringAlgoWrapper.h"

#include "CLUEstering/core/Clusterer.hpp"
#include "CLUEstering/core/ConvolutionalKernel.hpp"
#include "CLUEstering/core/DistanceMetrics.hpp"
#include "CLUEstering/data_structures/PointsDevice.hpp"

namespace ALPAKA_ACCELERATOR_NAMESPACE {

  using namespace cms::alpakatools;

  namespace {

    // Copies the seed flag of each rechit from CLUEstering and counts the layer clusters: one per seed, as
    // CLUEstering gives the k-th seed the cluster index k
    struct KernelMarkSeeds {
      ALPAKA_FN_ACC void operator()(const Acc1D& acc,
                                    const int32_t* isSeed,
                                    HGCalSoARecHitsExtraDeviceCollection::View recHitsClustering,
                                    uint32_t nRecHits) const {
        for (auto i : uniform_elements(acc, nRecHits)) {
          recHitsClustering[i].isSeed() = isSeed[i];
          if (isSeed[i]) {
            alpaka::atomicAdd(acc, &recHitsClustering.numberOfClustersScalar(), 1u);
          }
        }
      }
    };

    // Gives CLUEstering, through the alpaka allocator interface, the device caching allocator of CMSSW, which the
    // device buffers of the framework use too. The memory is allocated for the queue of the stream; a freed block is
    // reused only by work in the same queue or once the work submitted before the free has completed, so the buffers
    // can be freed while the kernels that use them are still in flight. The CachingAllocator ignores the alignment:
    // its blocks are device allocations, aligned to at least 256 bytes.
    class CachingAllocatorAdapter {
    public:
      explicit CachingAllocatorAdapter(Queue queue)
          : allocator_{&getDeviceCachingAllocator<Device, Queue>(alpaka::getDev(queue))}, queue_{std::move(queue)} {}

      void* allocate(std::size_t bytes, std::size_t /* alignment */) { return allocator_->allocate(bytes, queue_); }
      void deallocate(void* ptr) { allocator_->free(ptr); }

    private:
      CachingAllocator<Device, Queue>* allocator_;
      Queue queue_;
    };

    // Like make_device_buffer: the caching allocator where the device memory is cached, the native stream-ordered
    // alpaka allocations otherwise (the CPU backends, where the device memory is not cached, and the device
    // allocator policies other than Caching)
    constexpr bool kUseCachingAllocator =
        device_allocator_policy<Device> == AllocatorPolicy::Caching and not std::is_same_v<Device, alpaka::DevCpu>;
    using ClueAllocator = std::conditional_t<kUseCachingAllocator, CachingAllocatorAdapter, clue::DefaultAllocator>;
    static_assert(clue::concepts::allocator<ClueAllocator>);

    // A template, so that only the branch of the allocator in use is compiled
    template <typename TAllocator = ClueAllocator>
    auto makeAllocator(Queue const& queue) {
      if constexpr (std::is_same_v<TAllocator, clue::DefaultAllocator>) {
        return TAllocator{};
      } else {
        return TAllocator(queue);
      }
    }

  }  // namespace

  struct HGCalCLUEsteringAlgoWrapper::Clusterer {
    ClueAllocator allocator;
    clue::Clusterer<2, float, ClueAllocator> algo;
  };

  HGCalCLUEsteringAlgoWrapper::HGCalCLUEsteringAlgoWrapper(
      Queue const& queue, float dc, float kappa, float outlierDeltaFactor, bool isScintillator)
      : clusterer_{std::make_unique<Clusterer>(Clusterer{
            makeAllocator(queue),
            clue::Clusterer<2, float, ClueAllocator>(makeAllocator(queue), dc, kappa, dc * outlierDeltaFactor)})},
        isScintillator_{isScintillator} {
    if (isScintillator_) {
      clusterer_->algo.setWrappedCoordinates(0, 1);
    }
  }

  HGCalCLUEsteringAlgoWrapper::~HGCalCLUEsteringAlgoWrapper() = default;

  void HGCalCLUEsteringAlgoWrapper::setExtremes(std::pair<float, float> dim1, std::pair<float, float> dim2) {
    const std::pair<float, float> extremes[2] = {dim1, dim2};
    clusterer_->algo.setExtremes(extremes);
  }

  void HGCalCLUEsteringAlgoWrapper::run(Queue& queue,
                                        uint32_t nRecHits,
                                        std::span<const uint32_t> batchItemSizes,
                                        HGCalSoARecHitsDeviceCollection::ConstView recHits,
                                        HGCalSoARecHitsExtraDeviceCollection::View recHitsClustering) {
    auto nClusters = make_device_view<unsigned int>(queue, recHitsClustering.numberOfClustersScalar());
    alpaka::memset(queue, nClusters, 0x0);
    if (nRecHits == 0) {
      return;
    }

    clue::ConstPointsDevice<2, float> d_points(queue,
                                               static_cast<int32_t>(nRecHits),
                                               recHits.dim1().data(),
                                               recHits.dim2().data(),
                                               recHits.energy().data(),
                                               recHitsClustering.clusterIndex().data(),
                                               clusterer_->allocator);
    d_points.set_density_uncertainty(recHits.sigmaNoise());
    d_points.set_tags(recHits.detid());

    if (isScintillator_) {
      constexpr float kTwoPi = 2.f * static_cast<float>(M_PI);
      clusterer_->algo.make_clusters(queue,
                                     d_points,
                                     batchItemSizes,
                                     clue::PeriodicEuclideanMetric<2, float>{0.f, kTwoPi},
                                     clue::FlatKernel<float>{0.5f});
    } else {
      clusterer_->algo.make_clusters(queue, d_points, batchItemSizes);
    }

    // The kernel reads is_seed from d_points, which is destroyed when run() returns, possibly before the kernel has
    // run. This is safe: on the GPUs the buffer goes back to the caching allocator, which reuses it only in queue order
    // (or, without caching, CLUEstering frees it with the stream-ordered cudaFreeAsync/hipFreeAsync), and the CPU
    // backends free it in queue order too.
    constexpr uint32_t blockSize = 256;
    const auto workDivRecHits = make_workdiv<Acc1D>(divide_up_by(nRecHits, blockSize), blockSize);
    alpaka::exec<Acc1D>(
        queue, workDivRecHits, KernelMarkSeeds{}, d_points.view().is_seed().data(), recHitsClustering, nRecHits);
  }

}  // namespace ALPAKA_ACCELERATOR_NAMESPACE
