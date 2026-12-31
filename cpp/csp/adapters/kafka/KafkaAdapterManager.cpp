#include <csp/adapters/kafka/KafkaAdapterManager.h>
#include <csp/adapters/kafka/KafkaConsumer.h>
#include <csp/adapters/kafka/KafkaPublisher.h>
#include <csp/adapters/kafka/KafkaSubscriber.h>
#include <csp/engine/Dictionary.h>
#include <csp/core/Platform.h>

#include <iostream>
#include <librdkafka/rdkafkacpp.h>

namespace csp
{

INIT_CSP_ENUM( csp::adapters::kafka::KafkaStatusMessageType,
               "OK",
               "MSG_DELIVERY_FAILED",
               "MSG_SEND_ERROR",
               "MSG_RECV_ERROR"
);

}

namespace csp::adapters::kafka
{

class DeliveryReportCb : public RdKafka::DeliveryReportCb
{
public:
    DeliveryReportCb( KafkaAdapterManager * mgr ) : m_adapterManager( mgr )
    {
    }

    void dr_cb( RdKafka::Message &message ) final
    {
        /* If message.err() is non-zero the message delivery failed permanently
         * for the message. */
        if( message.err() )
        {
            std::string msg = "KafkaPublisher: Message delivery failed for topic " + message.topic_name() + ". Failure: " + message.errstr();
            m_adapterManager -> pushStatus( StatusLevel::ERROR, KafkaStatusMessageType::MSG_DELIVERY_FAILED, msg );
        }
    }
private:
    KafkaAdapterManager * m_adapterManager;
};

class EventCb : public RdKafka::EventCb
{
public:
    EventCb( KafkaAdapterManager * mgr ) : m_adapterManager( mgr ) {}

    void event_cb( RdKafka::Event & event ) override
    {
        if( event.severity() < RdKafka::Event::EVENT_SEVERITY_NOTICE )
        {
            std::string errmsg = "KafkaConsumer: error ( " + std::to_string( event.err() ) + "): " + RdKafka::err2str( ( RdKafka::ErrorCode ) event.err() ) + ". Reason: " + event.str();
            m_adapterManager -> pushStatus( StatusLevel::ERROR, KafkaStatusMessageType::GENERIC_ERROR, errmsg );
        }

        if( event.type() == RdKafka::Event::EVENT_ERROR )
        {
            //We shutdown the app if its a fatal error OR if its an authentication issue which has plagued users multiple times
            //Adding ERR__ALL_BROKERS_DOWN which happens when all brokers are down
            if( event.fatal() ||
                event.err() == RdKafka::ErrorCode::ERR__AUTHENTICATION ||
                event.err() == RdKafka::ErrorCode::ERR__ALL_BROKERS_DOWN )
            {
                m_adapterManager -> forceShutdown( RdKafka::err2str( ( RdKafka::ErrorCode ) event.err() ) + event.str() );
            }
        }
    }

private:
    KafkaAdapterManager * m_adapterManager;
};

KafkaAdapterManager::KafkaAdapterManager( csp::Engine * engine, const Dictionary & properties ) : AdapterManager( engine ),
                                                                                                  m_consumerIdx( 0 ),
                                                                                                  m_producerPollThreadActive( false ),
                                                                                                  m_unrecoverableError( false )
{
    m_maxThreads = properties.get<uint64_t>( "max_threads" );
    m_maxReplayQueueSize = properties.get<uint64_t>( "max_replay_queue_size" );
    m_pollTimeoutMs = properties.get<TimeDelta>( "poll_timeout" ).asMilliseconds();

    m_eventCb = std::make_unique<EventCb>( this );
    m_producerCb = std::make_unique<DeliveryReportCb>( this );

    std::string errstr;

    const Dictionary & rdKafkaProperties = *properties.get<DictionaryPtr>( "rd_kafka_conf_properties" );

    m_consumerConf.reset( RdKafka::Conf::create( RdKafka::Conf::CONF_GLOBAL ) );
    setConfProperties( m_consumerConf.get(), rdKafkaProperties );
    setConfProperties( m_consumerConf.get(), *properties.get<DictionaryPtr>( "rd_kafka_consumer_conf_properties" ) );
    if( properties.exists( "start_offset" ) )
    {
        //used later in start since we need starttime
        m_startOffsetProperty = properties.getUntypedValue( "start_offset" );
    }

    if( m_consumerConf -> set( "event_cb", m_eventCb.get(), errstr ) != RdKafka::Conf::CONF_OK )
        CSP_THROW( RuntimeException, "Failed to set consumer error cb: " << errstr );

    m_producerConf.reset( RdKafka::Conf::create( RdKafka::Conf::CONF_GLOBAL ) );
    setConfProperties( m_producerConf.get(), rdKafkaProperties );
    setConfProperties( m_producerConf.get(), *properties.get<DictionaryPtr>( "rd_kafka_producer_conf_properties" ) );
    if( m_producerConf -> set( "dr_cb", m_producerCb.get(), errstr ) != RdKafka::Conf::CONF_OK )
        CSP_THROW( RuntimeException, "Failed to set producer callback: " << errstr );
    if( m_producerConf -> set( "event_cb", m_eventCb.get(), errstr ) != RdKafka::Conf::CONF_OK )
        CSP_THROW( RuntimeException, "Failed to set producer error cb: " << errstr );
}

KafkaAdapterManager::~KafkaAdapterManager()
{
    // in case destructor is called before stop()
    if( m_producerPollThreadActive )
    {
        m_producerPollThreadActive = false;
        m_producerPollThread -> join();
    }

    // Destroy consumers / producer before the callbacks they use, since teardown can invoke them
    m_consumerVector.clear();
    m_producer.reset();
}

void KafkaAdapterManager::setConfProperties( RdKafka::Conf * conf, const Dictionary & properties )
{
    std::string errstr;

    for( auto it = properties.begin(); it != properties.end(); ++it )
    {
        std::string key = it.key();
        std::string value = properties.get<std::string>( key );
        if( conf -> set( key, value, errstr ) != RdKafka::Conf::CONF_OK )
            CSP_THROW( RuntimeException, "Failed to set property " << key << ": " << errstr );
    }
}

void KafkaAdapterManager::forceShutdown( const std::string & err )
{
    m_unrecoverableError = true;  // So we can alert the producer to stop trying to flush
    //Force all adapters replay complete so they dont stay blocked
    for( auto &[_,topicData] : m_topics )
        topicData.markReplayComplete();
    try
    {
        CSP_THROW( RuntimeException, "Kafka fatal error. " +  err );
    }
    catch( const RuntimeException & )
    {
        rootEngine() -> shutdown( std::current_exception() );
    }
}

void KafkaAdapterManager::start( DateTime starttime, DateTime endtime )
{
    std::string errstr;

    if( !m_staticPublishers.empty() || !m_dynamicPublishers.empty() )
    {
        m_producer.reset( RdKafka::Producer::create( m_producerConf.get(), errstr ) );
        if ( !m_producer )
        {
            CSP_THROW( RuntimeException, "Failed to create producer: " << errstr );
        }
    }

    // wildcard subscription has no guarantee of being in order 
    // we flag replay complete as soon as we identify it.
    for( auto &[_,topicData] : m_topics )
    {
        if( topicData.wildcardSubscriber )
            topicData.wildcardSubscriber -> flagReplayComplete();
    }

    // When replaying, feed keyed subscribers through one bounded stream per partition so that a large replay cant blow up memory.
    // Consumers pause partitions whose stream is full.  Adapters get bound to their partition's stream on their first message.
    // Skipped when consuming with a group_id ( no start_offset ) since we may only get assigned a subset of the partitions,
    // or when max_replay_queue_size is 0 ( unbounded replay )
    if( m_maxReplayQueueSize && !std::holds_alternative<std::monostate>( m_startOffsetProperty ) )
    {
        for( auto &[topic,topicData] : m_topics )
        {
            if( topicData.subscribers.empty() )
                continue;

            //topics we cant get partition info for fall back to unbounded replay
            size_t numPartitions = topicData.consumers.begin() -> first -> numPartitions( topic );
            if( numPartitions == 0 )
                continue;

            for( size_t partition = 0; partition < numPartitions; ++partition )
                topicData.streams.emplace_back( std::make_unique<PushPullStream>( rootEngine(), m_maxReplayQueueSize, false ) );

            //Flag inputs as using streams, will be assigned once we know them
            for( auto &[_,subscribers] : topicData.subscribers )
            {
                for( auto * subscriber : subscribers )
                    subscriber -> enableStreams();
            }
        }
    }

    // start all consumers
    for( auto & it : m_consumerVector )
        it -> start( starttime );

    // start all publishers
    for( auto & it : m_staticPublishers )
        it.second -> start( m_producer );

    for( auto & it : m_dynamicPublishers )
        it -> start( m_producer );

    AdapterManager::start( starttime, endtime );

    // waits for the first event or EOF on each partition, so needs to happen after consumers are started
    for( auto &[_,topicData] : m_topics )
    {
        for( auto & stream : topicData.streams )
            stream -> start();
    }

    if( !m_staticPublishers.empty() || !m_dynamicPublishers.empty() )
    {
        m_producerPollThreadActive = true;
        m_producerPollThread = std::make_unique<std::thread>( [ this ](){ pollProducers(); } );
    }
}

void KafkaAdapterManager::stop()
{
    AdapterManager::stop();

    // stop all consumers
    for( auto & it : m_consumerVector )
        it -> stop();

    // after consumers so nothing is pushed while the streams free their events
    for( auto &[_,topicData] : m_topics )
    {
        for( auto & stream : topicData.streams )
            stream -> stop();
    }

    if( m_producerPollThreadActive )
    {
        m_producerPollThreadActive = false;
        m_producerPollThread -> join();
    }

    // stop all publishers
    for( auto & it : m_staticPublishers )
        it.second -> stop();

    for( auto & it : m_dynamicPublishers )
        it -> stop();

    m_staticPublishers.clear();
    m_dynamicPublishers.clear();
    m_consumerVector.clear();
    m_producer.reset();
}

DateTime KafkaAdapterManager::processNextSimTimeSlice( DateTime time )
{
    // no sim data
    return DateTime::NONE();
}

void KafkaAdapterManager::pollProducers()
{
    while( m_producerPollThreadActive )
    {
        m_producer -> poll( m_pollTimeoutMs );
    }

    try
    {
        while( true )
        {
            auto rc = m_producer -> flush( 5000 );
            if( !rc || m_unrecoverableError )
                break;

            if( rc != RdKafka::ERR__TIMED_OUT )
                CSP_THROW( RuntimeException, "KafkaProducer failed to flush pending msgs on shutdown: " << RdKafka::err2str( rc ) );
        }
    }
    catch( ... )
    {
        rootEngine() -> shutdown( std::current_exception() );
    }
}

PushPullStream * KafkaAdapterManager::onMessage( RdKafka::Message * msg ) const
{
    auto topicIt = m_topics.find( msg -> topic_name() );
    if( topicIt == m_topics.end() )
    {
        std::string errmsg = "KafkaAdapterManager: Message received on unknown topic: " + msg -> topic_name() +
            " errcode: " + RdKafka::err2str( msg -> err() ) + " error: " + msg -> errstr();
        pushStatus( StatusLevel::ERROR, KafkaStatusMessageType::MSG_RECV_ERROR, errmsg );
        return nullptr;
    }
    auto & topicData = topicIt -> second;

    if( !msg -> key() )
    {
        std::string errmsg = "KafkaAdapterManager: Message received with null key on topic " + msg -> topic_name() + ".";
        pushStatus( StatusLevel::ERROR, KafkaStatusMessageType::MSG_RECV_ERROR, errmsg );
        return nullptr;
    }

    PushPullStream * stream = nullptr;
    auto subscribersIt = topicData.subscribers.find( *msg -> key() );
    if( subscribersIt != topicData.subscribers.end() )
    {
        bool live = topicData.flaggedReplayComplete;
        if( !live && !topicData.streams.empty() )
        {
            //partitions that are done replaying ( or new partitions we dont have a stream for ) are live
            auto partition = ( size_t ) msg -> partition();
            if( partition < topicData.streams.size() && !topicData.streams[ partition ] -> replayComplete() )
                stream = topicData.streams[ partition ].get();
            else
                live = true;
        }

        for( auto it : subscribersIt -> second )
            it -> onMessage( msg, live, stream );
    }

    //Note we always have to tick wildcard as live because it can get messages from multiple
    //partitions, some which may have done replaying and some not ( not to mention that data can be out of order )
    if( topicData.wildcardSubscriber )
        topicData.wildcardSubscriber -> onMessage( msg, true, nullptr );

    return stream;
}

//Called from individual consumers once that partitions they are servicing for a given topic have all hit EOF
void KafkaAdapterManager::markConsumerReplayDone( KafkaConsumer * consumer, const std::string & topic )
{
    auto topicIt = m_topics.find( topic );
    assert( topicIt != m_topics.end() );
    if( topicIt == m_topics.end() )
        return;

    topicIt -> second.markConsumerReplayDone( consumer );
}

//Called from consumers when a partition hits EOF
void KafkaAdapterManager::markPartitionReplayDone( const std::string & topic, int32_t partition )
{
    auto topicIt = m_topics.find( topic );
    if( topicIt == m_topics.end() )
        return;

    auto & streams = topicIt -> second.streams;
    if( ( size_t ) partition < streams.size() )
        streams[ partition ] -> flagReplayComplete();
}

/*** TopicData ***/
void KafkaAdapterManager::TopicData::addSubscriber( KafkaConsumer * consumer, const std::string & key, KafkaSubscriber * subscriber )
{
    consumers.emplace( consumer, false );
    if( key.empty() )
    {
        assert( wildcardSubscriber == nullptr );
        wildcardSubscriber = subscriber;
    }
    else
        subscribers[key].emplace_back( subscriber );
}

void KafkaAdapterManager::TopicData::markConsumerReplayDone( KafkaConsumer * consumer )
{
    auto it = consumers.find( consumer );
    assert( it != consumers.end() );
    it -> second = true;

    for( auto [_,done] : consumers )
    {
        if( !done )
            return;
    }

    //All consumer partitions for the given topic are done replaying
    markReplayComplete();
}

void KafkaAdapterManager::TopicData::markReplayComplete()
{
    //this can be called from multiple consumer threads
    bool prevVal = flaggedReplayComplete.exchange( true );
    if( !prevVal )
    {
        for( auto & stream : streams )
            stream -> flagReplayComplete();

        // Flag all regular subscribers
        for( auto& subscriberEntry : subscribers )
        {
            for( auto* subscriber : subscriberEntry.second )
                subscriber -> flagReplayComplete();
        }
    }
}
/*** end TopicData ***/

PushInputAdapter * KafkaAdapterManager::getInputAdapter( CspTypePtr & type, PushMode pushMode, const Dictionary & properties )
{
    std::string topic = properties.get<std::string>( "topic" );
    std::string key = properties.get<std::string>( "key" );
    KafkaSubscriber * subscriber = this -> getSubscriber( topic, key, properties );
    return subscriber -> getInputAdapter( type, pushMode, properties );
}

OutputAdapter * KafkaAdapterManager::getOutputAdapter( CspTypePtr & type, const Dictionary & properties )
{
    std::string topic = properties.get<std::string>( "topic" );
    try
    {
        auto key = properties.get<std::string>( "key" );
        auto pair = TopicKeyPair( topic, key );
        KafkaPublisher * publisher = this -> getStaticPublisher( pair, properties );
        return publisher -> getOutputAdapter( type, properties, key );
    }
    catch( TypeError & e )
    {
        auto key = properties.get<std::vector<Dictionary::Data>>( "key" );
        std::vector<std::string> keyFields;
        for( auto & it : key )
            keyFields.emplace_back( std::get<std::string>( it._data ) );

        KafkaPublisher * publisher = this -> getDynamicPublisher( topic, properties );
        return publisher -> getOutputAdapter( type, properties, keyFields );
    }
}

KafkaConsumer * KafkaAdapterManager::getConsumer( const Dictionary & properties )
{
    if( m_consumerVector.size() < m_maxThreads )
    {
        auto consumer = std::make_shared<KafkaConsumer>( this, properties );
        m_consumerVector.emplace_back( consumer );
        return consumer.get();
    }

    auto consumer = m_consumerVector[ m_consumerIdx++ ];
    if( m_consumerIdx >= m_maxThreads )
        m_consumerIdx = 0;
    return consumer.get();
}

KafkaSubscriber * KafkaAdapterManager::getSubscriber( const std::string & topic, const std::string & key, const Dictionary & properties )
{
    auto pair = TopicKeyPair( topic, key );
    auto rv = m_subscribers.emplace( pair, nullptr );

    if( rv.second )
    {
        std::unique_ptr<KafkaSubscriber> subscriber( new KafkaSubscriber( this, properties ) );
        rv.first -> second = std::move( subscriber );

        auto * consumer = this -> getConsumer( properties );
        consumer -> addTopic( topic );
        m_topics[ topic ].addSubscriber( consumer, key, rv.first -> second.get() );
    }

    return rv.first -> second.get();
}

// for static (string) keys, we create one publisher instance per <topic, key> pair
KafkaPublisher * KafkaAdapterManager::getStaticPublisher( const TopicKeyPair & pair, const Dictionary & properties )
{
    auto rv = m_staticPublishers.emplace( pair, nullptr );

    if( rv.second )
    {
        std::unique_ptr<KafkaPublisher> publisher( new KafkaPublisher( this, properties, pair.first ) );
        rv.first -> second = std::move( publisher );
    }

    KafkaPublisher * p = rv.first -> second.get();
    return p;
}

// for dynamic (struct) keys, we create one publisher instance per publish call
KafkaPublisher * KafkaAdapterManager::getDynamicPublisher( const std::string & topic, const Dictionary & properties )
{
    auto * p = new KafkaPublisher( this, properties, topic );
    m_dynamicPublishers.emplace_back( p );
    return p;
}

}
